"""Task 1: tutti i modelli di classificazione.

Eseguire dalla root del repository:
    python -m src.classification.classification                    # tutti i modelli
    python -m src.classification.classification --models sentemb   # solo alcuni

Qui si producono le predizioni, nel formato di src/metrics.py (colonne: claim_id, pred):
    results/classification/<modello>__<variante>.csv              test
    results/classification/validation/<modello>__<variante>.csv   validation (modello scelto)
con `pred` = etichetta numerica (0 false, 1 mixture, 2 true, 3 unproven).
Il C scelto e la macro-F1 di validation per ogni C sono in
    results/classification/val_selection.csv
Le metriche si calcolano poi con:
    python -m src.metrics results/classification/*__*.csv --split test --format csv
"""

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from src.data import EMBEDDING_MODEL, _embedding_model, split_sentences

DATA_PROCESSED_PATH = "data/processed"
RESULTS_PATH = Path("results/classification")
VAL_SELECTION_PATH = RESULTS_PATH / "val_selection.csv"
SEED = 42

# scikit-learn >= 1.10 suggerisce alpha = 1/C al posto di C. Usiamo C perché alpha
# non esiste nelle versioni precedenti (requirements: scikit-learn>=1.3).
warnings.filterwarnings("ignore", message="'C' was deprecated", category=FutureWarning)

train = pd.read_parquet(f"{DATA_PROCESSED_PATH}/train.parquet")
test = pd.read_parquet(f"{DATA_PROCESSED_PATH}/test.parquet")
validation = pd.read_parquet(f"{DATA_PROCESSED_PATH}/validation.parquet")


def save_predictions(df: pd.DataFrame, pred, model: str, variant: str,
                     split: str = "test") -> None:
    """Scrive <model>__<variant>.csv (colonne claim_id, pred) in results/classification/
    per il test, in results/classification/validation/ per il validation."""
    folder = RESULTS_PATH if split == "test" else RESULTS_PATH / split
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{model}__{variant}.csv"
    pd.DataFrame({"claim_id": df["claim_id"], "pred": pred}).to_csv(path, index=False)
    print(f"salvato {path}")


def log_val_selection(rows: list[dict]) -> None:
    """Aggiorna val_selection.csv: una riga per (modello, variante, C).

    Le righe già presenti per lo stesso modello e variante vengono sostituite, così
    rilanciare un solo modello non cancella quelle degli altri.
    """
    new = pd.DataFrame(rows)
    if VAL_SELECTION_PATH.exists():
        old = pd.read_csv(VAL_SELECTION_PATH)
        keys = set(zip(new["model"], new["variant"]))
        old = old[[k not in keys for k in zip(old["model"], old["variant"])]]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(VAL_SELECTION_PATH, index=False)


# ---------------------------------------------------------------------------
# Scelta di C sul validation (comune a tutti i modelli con un iperparametro C)
# ---------------------------------------------------------------------------
# Valori di C provati sul validation (scala logaritmica: ogni passo circa x3).
C_GRID = [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30]


def select_and_predict(model_name: str, variant: str, make_model,
                       X_train, X_val, X_test) -> None:
    """Sceglie C sul validation, poi predice validation e test con il modello scelto.

    `make_model(C)` restituisce un modello nuovo (non allenato). Gli X possono essere
    DataFrame (TF-IDF: la pipeline sceglie le colonne) o matrici (embedding).
    """
    print(f"\n===== {model_name} | {variant} =====")

    # 1) Fit sul train, macro-F1 sul validation. Il test non si tocca.
    rows, best_C, best_f1, best_model = [], None, -1.0, None
    for C in C_GRID:
        model = make_model(C).fit(X_train, train["label"])
        f1 = f1_score(validation["label"], model.predict(X_val), average="macro")
        print(f"  C={C:<5}  macro-F1 val = {f1:.3f}")
        rows.append({"model": model_name, "variant": variant, "C": C, "val_macro_f1": f1})
        if f1 > best_f1:  # a parità vince il C più piccolo (visto per primo)
            best_C, best_f1, best_model = C, f1, model

    if best_C in (C_GRID[0], C_GRID[-1]):
        print("  attenzione: il C migliore è al bordo della griglia, conviene allargarla")
    print(f"  -> C scelto = {best_C} (macro-F1 val = {best_f1:.3f})")
    for row in rows:
        row["chosen"] = row["C"] == best_C
    log_val_selection(rows)

    # 2) Il modello scelto è già allenato sul train: predizioni salvate, test una volta sola.
    save_predictions(validation, best_model.predict(X_val), model_name, variant, split="validation")
    save_predictions(test, best_model.predict(X_test), model_name, variant)


# ---------------------------------------------------------------------------
# Baseline banali: DummyClassifier
# ---------------------------------------------------------------------------
# Non guardano il testo: sono il "pavimento" che ogni modello deve superare.
# - most_frequent: predice sempre la classe più frequente del train ("true")
# - stratified:    predice a caso rispettando le proporzioni delle classi del train
# Non usano l'input, quindi una sola esecuzione vale per tutte e tre le varianti
# (variante "no_input"). Non hanno iperparametri: si predice direttamente il test.

DUMMY_STRATEGIES = ["most_frequent", "stratified"]


def run_dummy() -> None:
    for strategy in DUMMY_STRATEGIES:
        model = DummyClassifier(strategy=strategy, random_state=SEED)
        # Il Dummy non usa X: basta una colonna vuota con il numero giusto di righe.
        model.fit(np.zeros((len(train), 1)), train["label"])
        for split, df in [("validation", validation), ("test", test)]:
            pred = model.predict(np.zeros((len(df), 1)))
            save_predictions(df, pred, f"dummy_{strategy}", "no_input", split=split)


# ---------------------------------------------------------------------------
# TF-IDF + classificatore lineare (Logistic Regression, LinearSVC)
# ---------------------------------------------------------------------------
# Tre varianti di input (analisi 1). Per ognuna: la colonna dell'evidenza da usare
# accanto al claim, oppure None se il modello vede solo il claim.
VARIANTS = {
    "claim_only": None,
    "claim_evidence": "evidence",
    "claim_evidence_masked": "evidence_masked",
}


def make_tfidf() -> TfidfVectorizer:
    return TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),   # parole singole e coppie di parole ("no evidence")
        min_df=2,             # ignora i termini che compaiono in un solo documento
        max_df=0.9,           # ignora i termini presenti in più del 90% dei documenti
        sublinear_tf=True,    # 1 + log(tf): una parola ripetuta 10 volte non pesa 10 volte
        # Niente stop_words="english": la lista di sklearn toglie anche "no", "not", "nor",
        # che per capire se un claim è falso sono parole importanti.
    )


CLASSIFIERS = {
    # Logistic Regression: perdita logistica, dà anche le probabilità.
    "tfidf_lr": lambda C: LogisticRegression(
        C=C,
        class_weight="balanced",  # le classi rare (unproven, mixture) pesano di più
        max_iter=3000,
        random_state=SEED,
    ),
    # LinearSVC: SVM lineare (hinge loss). Niente probabilità, ma per le metriche basta `pred`.
    "tfidf_svc": lambda C: LinearSVC(
        C=C,
        class_weight="balanced",
        max_iter=5000,
        random_state=SEED,
    ),
}


def make_tfidf_pipeline(evidence_col: str | None, clf) -> Pipeline:
    """TF-IDF separato per claim ed evidenza, affiancati, seguiti dal classificatore `clf`.

    Ogni blocco viene normalizzato per conto suo, quindi il claim (corto) non viene
    "diluito" dall'evidenza (lunga). Nessun peso extra fra i due blocchi.
    Le feature sono le stesse per tutti i classificatori: cambia solo il modello finale.
    """
    blocks = [("claim", make_tfidf(), "claim")]
    if evidence_col is not None:
        blocks.append(("evidence", make_tfidf(), evidence_col))

    return Pipeline([
        ("features", ColumnTransformer(blocks)),
        ("clf", clf),
    ])


def run_tfidf(model_name: str) -> None:
    """Per ogni variante: C scelto sul validation, poi una sola predizione sul test."""
    make_clf = CLASSIFIERS[model_name]
    for variant, evidence_col in VARIANTS.items():
        select_and_predict(
            model_name, variant,
            lambda C: make_tfidf_pipeline(evidence_col, make_clf(C)),
            train, validation, test,  # la pipeline prende da sola le colonne che le servono
        )


# ---------------------------------------------------------------------------
# Sentence embeddings + Logistic Regression
# ---------------------------------------------------------------------------
# Un modello pre-addestrato (lo stesso di data.py per scegliere l'evidenza) trasforma
# ogni testo in un vettore di 384 numeri che ne riassume il significato. Il modello
# resta congelato: si allena solo la Logistic Regression sopra i vettori.

SPLITS = {"train": train, "validation": validation, "test": test}
EMB_CACHE = Path("data/embeddings") / EMBEDDING_MODEL.split("/")[-1]

# nome del modello -> se aggiungere i termini di relazione |c - e| e c * e
SENTEMB_MODELS = {"sentemb_lr": False, "sentemb_lr_rel": True}


def _encode(texts: list[str], model) -> np.ndarray:
    return model.encode(texts, batch_size=64, normalize_embeddings=True,
                        convert_to_numpy=True, show_progress_bar=True)


def embed_column(df: pd.DataFrame, col: str, model) -> np.ndarray:
    """Un vettore per riga della colonna `col`.

    Claim: un vettore per claim. Evidenza: un vettore per frase, poi la media delle
    frasi della riga (rinormalizzata). Così niente viene tagliato dal limite di
    lunghezza del modello (256 token, superato dal 12% delle evidenze).
    Una riga senza frasi (evidenza mascherata rimasta vuota) resta un vettore di zeri.
    """
    if col == "claim":
        return _encode(df["claim"].tolist(), model)

    sentences = [split_sentences(t) for t in df[col]]
    flat = _encode([s for sents in sentences for s in sents], model)  # un solo encode, più veloce
    out = np.zeros((len(df), flat.shape[1]), dtype=np.float32)
    start = 0
    for i, sents in enumerate(sentences):
        if sents:
            v = flat[start:start + len(sents)].mean(axis=0)
            out[i] = v / np.linalg.norm(v)
        start += len(sents)
    return out


def load_embeddings(split: str, col: str) -> np.ndarray:
    """Embedding di una colonna di uno split, calcolati una volta e poi letti da disco.

    La cache contiene anche i claim_id: se non coincidono con quelli del parquet
    (dati rigenerati), gli embedding vengono ricalcolati.
    """
    df = SPLITS[split]
    ids = df["claim_id"].to_numpy(dtype=str)  # stringhe numpy, non oggetti Python
    path = EMB_CACHE / f"{split}__{col}.npz"
    if path.exists():
        try:
            cached = np.load(path)
            if np.array_equal(cached["claim_id"], ids):
                return cached["emb"]
            print(f"  {path}: claim_id diversi dal parquet, ricalcolo")
        except ValueError:  # file scritto in un formato non leggibile: si ricalcola
            print(f"  {path}: cache non leggibile, ricalcolo")

    print(f"  calcolo embedding: {split} / {col}")
    emb = embed_column(df, col, _embedding_model(EMBEDDING_MODEL))
    EMB_CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(path, emb=emb, claim_id=ids)
    return emb


def sentemb_features(split: str, evidence_col: str | None, relation: bool) -> np.ndarray:
    """[c] (solo claim), [c, e] (affiancati) oppure [c, e, |c - e|, c * e] (con relazione)."""
    c = load_embeddings(split, "claim")
    if evidence_col is None:
        return c
    e = load_embeddings(split, evidence_col)
    blocks = [c, e]
    if relation:
        blocks += [np.abs(c - e), c * e]  # quanto differiscono e dove vanno d'accordo
    return np.hstack(blocks)


def make_sentemb_lr(C: float) -> Pipeline:
    return Pipeline([
        ("scale", StandardScaler()),           # media e varianza calcolate sul train
        ("clf", CLASSIFIERS["tfidf_lr"](C)),   # stessa LR delle baseline TF-IDF
    ])


def run_sentemb() -> None:
    for model_name, relation in SENTEMB_MODELS.items():
        for variant, evidence_col in VARIANTS.items():
            if relation and evidence_col is None:
                continue  # senza evidenza non c'è nessuna relazione da calcolare
            X = {s: sentemb_features(s, evidence_col, relation) for s in SPLITS}
            select_and_predict(model_name, variant, make_sentemb_lr,
                               X["train"], X["validation"], X["test"])


RUNNERS = {
    "dummy": run_dummy,
    "tfidf_lr": lambda: run_tfidf("tfidf_lr"),
    "tfidf_svc": lambda: run_tfidf("tfidf_svc"),
    "sentemb": run_sentemb,
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Task 1: modelli di classificazione")
    parser.add_argument("--models", nargs="+", choices=list(RUNNERS), default=list(RUNNERS),
                        help="quali modelli lanciare (default: tutti)")
    for name in parser.parse_args().models:
        RUNNERS[name]()
