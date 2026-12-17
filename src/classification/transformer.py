"""Task 1: transformer biomedico fine-tuned (PubMedBERT di default, BioBERT o BERT-base).

A differenza dei sentence embeddings, qui il transformer NON è congelato: tutti i
pesi vengono aggiornati sul nostro train, insieme a un piccolo strato finale che
predice le 4 classi.

Input: la coppia (claim, evidenza) come due segmenti, [CLS] claim [SEP] evidenza [SEP],
tagliata a 512 token togliendo solo dall'evidenza. Nella variante claim_only il
modello vede solo il claim.

Eseguire dalla root del repository:
    # Confronto di due learning rate e test con il checkpoint selezionato
    python -m src.classification.run_transformers --model pubmedbert --variant claim_evidence
    # 1) fine-tuning: l'epoca migliore si sceglie sulla macro-F1 di validation
    python -m src.classification.transformer train --variant claim_evidence
    python -m src.classification.transformer train --variant claim_only --model biobert
    # 2) predizioni sul test con il checkpoint scelto: una volta sola, alla fine
    python -m src.classification.transformer predict --variant claim_evidence --split test

Iperparametri (learning rate, epoche) si scelgono solo sul validation. Per provare
più learning rate: un `train` per valore con --lr, poi si confronta la macro-F1 di
validation in results/classification/training_logs/ e si tiene il migliore
(il checkpoint viene sovrascritto: rilanciare `train` con il valore scelto).

File prodotti:
    models/<modello>__<variante>/best/                          checkpoint (non versionato)
    results/classification/validation/<modello>__<variante>.csv  predizioni validation
    results/classification/<modello>__<variante>.csv             predizioni test
    results/classification/training_logs/<modello>__<variante>__lr<lr>.csv
                                                                 loss e macro-F1 per epoca

Tempi: BERT-base su ~9.800 esempi è pesante sul Mac (MPS); con una GPU (es. Colab)
ogni epoca richiede pochi minuti.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from tqdm import tqdm

from src.data import LABELS, ROOT, load_clean, mask_verdicts

RESULTS = ROOT / "results" / "classification"
MODELS_DIR = ROOT / "models"
SEED = 42
MAX_TOKENS = 512        # limite di BERT; con claim + 5 frasi si supera solo raramente
NUM_LABELS = len(LABELS)  # 0 false, 1 mixture, 2 true, 3 unproven

# nome breve (usato nei file) -> modello su Hugging Face
MODELS = {
    # PubMedBERT: pre-addestrato da zero su abstract e articoli di PubMed (vocabolario biomedico)
    "pubmedbert": "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext",
    # BioBERT: BERT-base con pre-addestramento continuato su PubMed (vocabolario di BERT)
    "biobert": "dmis-lab/biobert-base-cased-v1.2",
    # BERT-base generico: confronto (livello "extra" del piano)
    "bert": "bert-base-uncased",
}

# I due nuovi filtri si applicano su richiesta, senza modificare i parquet.
BASE_VARIANTS = {
    "claim_only": None,
    "claim_evidence": "evidence",
    "claim_evidence_masked": "evidence_masked",
}
MASK_VARIANTS = {
    "claim_evidence_masked_aggressive": "aggressive",
    "claim_evidence_masked_extended": "extended",
}
VARIANTS = {**BASE_VARIANTS, **{k: f"evidence_masked_{v}" for k, v in MASK_VARIANTS.items()}}


def load_variant(split: str, variant: str) -> pd.DataFrame:
    """Deriva ogni maschera dall'evidenza originale, anche in predizione."""
    df = load_clean(split)
    if variant in MASK_VARIANTS:
        filtered = mask_verdicts(df["evidence"], mode=MASK_VARIANTS[variant])
        df[VARIANTS[variant]] = filtered
        print(f"{split} {variant}: {filtered.str.strip().eq('').sum()} evidenze vuote su {len(df)}")
    return df


def _device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def _model_dir(model: str, variant: str) -> Path:
    return MODELS_DIR / f"{model}__{variant}"


def _encode(tokenizer, df: pd.DataFrame, evidence_col: str | None,
            with_labels: bool) -> list[dict]:
    """Tokenizza claim (ed evidenza). Il padding si fa dopo, batch per batch."""
    if evidence_col is None:
        enc = tokenizer(df["claim"].tolist(), truncation=True, max_length=MAX_TOKENS)
    else:
        # only_second: se la coppia supera 512 token si accorcia l'evidenza, mai il claim
        enc = tokenizer(df["claim"].tolist(), df[evidence_col].tolist(),
                        truncation="only_second", max_length=MAX_TOKENS)
    rows = [dict(zip(enc.keys(), values)) for values in zip(*enc.values())]
    if with_labels:
        for row, label in zip(rows, df["label"].astype(int)):
            row["labels"] = label
    return rows


def _class_weights(labels: pd.Series) -> torch.Tensor:
    """Pesi "balanced" come class_weight="balanced" di scikit-learn: n / (k * n_classe).

    Senza pesi il modello tenderebbe a ignorare unproven (3% del train).
    """
    counts = np.bincount(labels.astype(int), minlength=NUM_LABELS)
    return torch.tensor(len(labels) / (NUM_LABELS * counts), dtype=torch.float)


def _compute_metrics(eval_pred) -> dict:
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "macro_f1": f1_score(labels, preds, average="macro", labels=list(range(NUM_LABELS))),
        "accuracy": accuracy_score(labels, preds),
    }


def train(model: str, variant: str, epochs: int = 4, lr: float = 2e-5,
          batch_size: int = 16, grad_accum: int = 1, seed: int = SEED,
          resume: bool = False) -> Path:
    """Fine-tuning sul train; dopo ogni epoca macro-F1 sul validation; si tiene la migliore."""
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                              DataCollatorWithPadding, Trainer, TrainingArguments, set_seed)

    set_seed(seed)
    evidence_col = VARIANTS[variant]
    model_name = MODELS[model]
    out_dir = _model_dir(model, variant)
    checkpoint = None
    if resume:
        from transformers.trainer_utils import get_last_checkpoint
        checkpoint = get_last_checkpoint(str(out_dir / "checkpoints"))
        if not checkpoint:
            raise FileNotFoundError(f"Nessun checkpoint per {model} {variant}")
        scheduler = torch.load(Path(checkpoint) / "scheduler.pt", map_location="cpu", weights_only=True)
        if set(scheduler["base_lrs"]) != {lr}:
            raise ValueError(f"Learning rate del checkpoint incompatibile con {lr:g}")
        print(f"Ripresa da {checkpoint}, lr={lr:g}")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    net = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=NUM_LABELS,
        id2label=LABELS,
        label2id={name: i for i, name in LABELS.items()},
    )

    train_df = load_variant("train", variant)
    val_df = load_variant("validation", variant)
    weights = _class_weights(train_df["label"])
    print(f"pesi delle classi: { {LABELS[i]: round(float(w), 2) for i, w in enumerate(weights)} }")

    class WeightedTrainer(Trainer):
        """Trainer con cross-entropy pesata per classe."""

        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            labels = inputs.pop("labels")
            outputs = model(**inputs)
            loss_fn = torch.nn.CrossEntropyLoss(weight=weights.to(outputs.logits.device))
            loss = loss_fn(outputs.logits, labels)
            return (loss, outputs) if return_outputs else loss

    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    args = TrainingArguments(
        output_dir=str(out_dir / "checkpoints"),
        num_train_epochs=epochs,
        learning_rate=lr,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=32,
        gradient_accumulation_steps=grad_accum,
        weight_decay=0.01,
        warmup_steps=0.06,             # float < 1 = frazione dei passi: il primo 6% fa salire il lr da 0
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,            # tiene su disco solo il checkpoint migliore
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        bf16=bf16,
        fp16=torch.cuda.is_available() and not bf16,
        logging_steps=50,
        report_to="none",
        seed=seed,
    )
    trainer = WeightedTrainer(
        model=net,
        args=args,
        data_collator=DataCollatorWithPadding(tokenizer),  # padding alla lunghezza del batch
        train_dataset=_encode(tokenizer, train_df, evidence_col, with_labels=True),
        eval_dataset=_encode(tokenizer, val_df, evidence_col, with_labels=True),
        processing_class=tokenizer,
        compute_metrics=_compute_metrics,
    )
    trainer.train(resume_from_checkpoint=checkpoint)

    best = out_dir / "best"
    trainer.save_model(str(best))
    tokenizer.save_pretrained(str(best))

    # Andamento per epoca (versionato: serve per il report e per scegliere lr/epoche)
    log_dir = RESULTS / "training_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log = pd.DataFrame(trainer.state.log_history)
    log.insert(0, "lr", lr)
    log.insert(0, "seed", seed)
    log_path = log_dir / f"{model}__{variant}__lr{lr:g}.csv"
    log.to_csv(log_path, index=False)
    print(f"checkpoint migliore: {trainer.state.best_model_checkpoint} -> {best}")
    print(f"macro-F1 val migliore: {trainer.state.best_metric:.3f}   log: {log_path}")

    # Predizioni di validation del modello scelto, nel formato di src/metrics.py
    predict(model, variant, "validation", batch_size=args.per_device_eval_batch_size)
    return best


@torch.no_grad()
def predict(model: str, variant: str, split: str, batch_size: int = 32) -> Path:
    """Predizioni con il checkpoint scelto. Sul test: una volta sola, alla fine."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding

    best = _model_dir(model, variant) / "best"
    if not best.exists():
        raise FileNotFoundError(f"{best} non esiste: lanciare prima `train`")

    device = _device()
    tokenizer = AutoTokenizer.from_pretrained(best)
    net = AutoModelForSequenceClassification.from_pretrained(best).to(device).eval()
    collate = DataCollatorWithPadding(tokenizer)

    df = load_variant(split, variant)
    rows = _encode(tokenizer, df, VARIANTS[variant], with_labels=False)
    preds = []
    for start in tqdm(range(0, len(rows), batch_size), desc=f"{model} {variant} {split}"):
        batch = collate(rows[start:start + batch_size]).to(device)
        preds.extend(net(**batch).logits.argmax(dim=-1).cpu().tolist())

    folder = RESULTS if split == "test" else RESULTS / split
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{model}__{variant}.csv"
    pd.DataFrame({"claim_id": df["claim_id"], "pred": preds}).to_csv(path, index=False)
    print(f"salvato {path}")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="fine-tuning, epoca migliore scelta sul validation")
    p_pred = sub.add_parser("predict", help="predizioni con il checkpoint scelto")
    for p in (p_train, p_pred):
        p.add_argument("--model", choices=list(MODELS), default="pubmedbert")
        p.add_argument("--variant", choices=list(VARIANTS), required=True)

    p_train.add_argument("--epochs", type=int, default=4)
    p_train.add_argument("--lr", type=float, default=2e-5)
    p_train.add_argument("--batch-size", type=int, default=16)
    p_train.add_argument("--grad-accum", type=int, default=1,
                         help="accumula i gradienti su più batch (se la memoria non basta)")
    p_train.add_argument("--seed", type=int, default=SEED)
    p_train.add_argument("--resume", action="store_true", help="riprendi dall'ultimo checkpoint")
    p_pred.add_argument("--split", choices=["validation", "test"], required=True)

    args = parser.parse_args()
    if args.command == "train":
        train(args.model, args.variant, epochs=args.epochs, lr=args.lr,
              batch_size=args.batch_size, grad_accum=args.grad_accum, seed=args.seed, resume=args.resume)
    else:
        predict(args.model, args.variant, args.split)


if __name__ == "__main__":
    main()
