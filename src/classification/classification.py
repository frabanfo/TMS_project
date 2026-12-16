"""Task 1: tutti i modelli di classificazione.

Eseguire dalla root del repository:  python -m src.classification.classification

Qui si producono solo le predizioni sul test, nel formato di src/metrics.py:
    results/classification/<modello>__<variante>.csv   colonne: claim_id, pred
con `pred` = etichetta numerica (0 false, 1 mixture, 2 true, 3 unproven).
Le metriche si calcolano poi con:
    python -m src.metrics results/classification/*.csv --split test
"""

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
from sklearn.svm import LinearSVC

DATA_PROCESSED_PATH = "data/processed"
RESULTS_PATH = Path("results/classification")
SEED = 42

# scikit-learn >= 1.10 suggerisce alpha = 1/C al posto di C. Usiamo C perché alpha
# non esiste nelle versioni precedenti (requirements: scikit-learn>=1.3).
warnings.filterwarnings("ignore", message="'C' was deprecated", category=FutureWarning)

train = pd.read_parquet(f"{DATA_PROCESSED_PATH}/train.parquet")
test = pd.read_parquet(f"{DATA_PROCESSED_PATH}/test.parquet")
validation = pd.read_parquet(f"{DATA_PROCESSED_PATH}/validation.parquet")


def save_predictions(df: pd.DataFrame, pred, model: str, variant: str) -> None:
    """Scrive results/classification/<model>__<variant>.csv con colonne claim_id, pred."""
    RESULTS_PATH.mkdir(parents=True, exist_ok=True)
    path = RESULTS_PATH / f"{model}__{variant}.csv"
    pd.DataFrame({"claim_id": df["claim_id"], "pred": pred}).to_csv(path, index=False)
    print(f"salvato {path}")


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
        pred = model.predict(np.zeros((len(test), 1)))
        save_predictions(test, pred, f"dummy_{strategy}", "no_input")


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

# Valori di C provati sul validation (scala logaritmica: ogni passo circa x3).
C_GRID = [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30]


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
    y_train, y_val = train["label"], validation["label"]

    for variant, evidence_col in VARIANTS.items():
        print(f"\n===== {model_name} | {variant} =====")

        # 1) Scelta di C: fit sul train, macro-F1 sul validation. Il test non si tocca.
        best_C, best_f1, best_model = None, -1.0, None
        for C in C_GRID:
            model = make_tfidf_pipeline(evidence_col, make_clf(C)).fit(train, y_train)
            f1 = f1_score(y_val, model.predict(validation), average="macro")
            print(f"  C={C:<5}  macro-F1 val = {f1:.3f}")
            if f1 > best_f1:  # a parità vince il C più piccolo (visto per primo)
                best_C, best_f1, best_model = C, f1, model

        if best_C in (C_GRID[0], C_GRID[-1]):
            print("  attenzione: il C migliore è al bordo della griglia, conviene allargarla")
        print(f"  -> C scelto = {best_C} (macro-F1 val = {best_f1:.3f})")

        # 2) Il modello migliore è già allenato sul train: predizione sul test una volta sola.
        save_predictions(test, best_model.predict(test), model_name, variant)


if __name__ == "__main__":
    run_dummy()
    for name in CLASSIFIERS:
        run_tfidf(name)
