"""Metriche comuni, usate da tutti i modelli.

Classificazione: macro-F1 (principale), accuracy, F1 per classe
(quella di `unproven` sempre riportata a parte), matrice di confusione.

Summarization: ROUGE-1/2/L e BERTScore.

Formato delle predizioni, uguale per tutti (colonne: claim_id, pred):
    test         results/classification/<modello>__<variante>.csv
                 results/summarization/<modello>.csv
    validation   results/classification/validation/<modello>__<variante>.csv
                 results/summarization/validation/<modello>.csv
dove <variante> è claim_only, claim_evidence oppure claim_evidence_masked (analisi 1).
Il validation serve a scegliere gli iperparametri; il test si usa una volta sola,
con la configurazione scelta. `claim_id` va letto come stringa
(pd.read_csv(..., dtype={"claim_id": str})), come nei parquet.

Uso:
    python -m src.metrics results/summarization/validation/*.csv \\
        --task summarization --split validation --format csv

Di default i risultati vanno in results/<task>/<split>_metrics.<format> e
sovrascrivono quelli precedenti. Per valutare un modello nuovo senza perdere
gli altri, usare --output, ad esempio:
    --output results/summarization/validation_metrics_bart.csv

Significatività (solo summarization): con --compare il primo CSV è il sistema
di riferimento e ogni altro CSV viene confrontato con lui con un bootstrap
appaiato sul ROUGE. Default: results/<task>/<split>_bootstrap.<format>.
    python -m src.metrics results/summarization/lead3.csv \\
        results/summarization/textrank2.csv results/summarization/textrank_claim2.csv \\
        --task summarization --split test --format csv --compare
"""

import argparse
import json
from collections.abc import Iterable
from pathlib import Path
from statistics import mean

import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from src.data import LABELS, ROOT, load_clean
from src.summarization.metrics import paired_bootstrap, summarization_metrics


def classification_metrics(y_true: Iterable[int], y_pred: Iterable[int]) -> dict:
    """Calcola le metriche da etichette PUBHEALTH già allineate per esempio.

    Macro-F1 e matrice usano tutte e quattro le classi, nell'ordine indicato
    da `labels`. Una classe assente sia dai riferimenti sia dalle predizioni
    contribuisce con F1 pari a 0. La matrice ha le classi vere sulle righe e
    quelle predette sulle colonne.
    """
    y_true = list(y_true)
    y_pred = list(y_pred)
    if not y_true or len(y_true) != len(y_pred):
        raise ValueError("y_true e y_pred devono avere la stessa lunghezza e almeno un elemento")
    unknown_labels = (set(y_true) | set(y_pred)).difference(LABELS)
    if unknown_labels:
        raise ValueError(f"Etichette PUBHEALTH non valide: {unknown_labels!r}")

    label_ids = list(LABELS)
    label_names = [LABELS[label_id] for label_id in label_ids]
    scores = f1_score(y_true, y_pred, labels=label_ids, average=None, zero_division=0)
    f1_per_class = dict(zip(label_names, scores.tolist()))
    matrix = confusion_matrix(y_true, y_pred, labels=label_ids)

    return {
        "macro_f1": mean(f1_per_class.values()),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_per_class": f1_per_class,
        "f1_unproven": f1_per_class["unproven"],
        "support_per_class": dict(zip(label_names, matrix.sum(axis=1).tolist())),
        "labels": label_names,
        "confusion_matrix": matrix.tolist(),
    }


def _align(reference: pd.DataFrame, predictions: pd.DataFrame, path: Path) -> pd.DataFrame:
    rows = reference.merge(predictions, on="claim_id", how="outer", validate="one_to_one",
                           indicator=True)
    if not rows["_merge"].eq("both").all():
        missing = rows["_merge"].eq("left_only").sum()
        extra = rows["_merge"].eq("right_only").sum()
        raise ValueError(f"{path}: {missing} claim senza predizione, {extra} claim fuori split")
    return rows


def _summary_rows(reference: pd.DataFrame, csv_path: Path) -> pd.DataFrame:
    """claim_id, explanation, pred for the claims with an explanation, sorted by claim_id."""
    predictions = pd.read_csv(csv_path, usecols=["claim_id", "pred"], dtype=str,
                              keep_default_na=False)
    eligible = reference["has_explanation"]
    excluded = reference.loc[~eligible, "claim_id"]
    rows = _align(reference.loc[eligible, ["claim_id", "explanation"]],
                  predictions.loc[~predictions["claim_id"].isin(excluded)], csv_path)
    return rows.sort_values("claim_id", ignore_index=True)


def evaluate_summaries(reference: pd.DataFrame, csv_path: Path) -> dict:
    """Confronta la colonna pred con explanation per i claim provvisti di spiegazione."""
    rows = _summary_rows(reference, csv_path)
    return summarization_metrics(rows["explanation"], rows["pred"])


def compare_summaries(reference: pd.DataFrame, baseline: Path, others: list[Path]) -> list[dict]:
    """Paired bootstrap of each system in `others` against `baseline`, one row per ROUGE type."""
    base = _summary_rows(reference, baseline)
    out = []
    for path in others:
        rows = _summary_rows(reference, path)
        for metric, stats in paired_bootstrap(base["explanation"], base["pred"], rows["pred"]).items():
            out.append({"system_a": baseline.name, "system_b": path.name, "metric": metric, **stats})
    return out


def evaluate_predictions(reference: pd.DataFrame, csv_path: Path) -> dict:
    predictions = pd.read_csv(csv_path, usecols=["claim_id", "pred"], dtype={"claim_id": str})
    rows = _align(reference[["claim_id", "label"]], predictions, csv_path)
    return classification_metrics(rows["label"], rows["pred"])


def _classification_csv_row(report: dict) -> dict:
    row = {key: report[key] for key in ("predictions_file", "macro_f1", "accuracy")}
    for label in report["labels"]:
        row[f"f1_{label}"] = report["f1_per_class"][label]
        row[f"support_{label}"] = report["support_per_class"][label]
    for actual, counts in zip(report["labels"], report["confusion_matrix"]):
        for predicted, count in zip(report["labels"], counts):
            row[f"cm_actual_{actual}_pred_{predicted}"] = count
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description="Valuta uno o più CSV PUBHEALTH con claim_id,pred.")
    parser.add_argument("predictions", type=Path, nargs="+")
    parser.add_argument("--task", choices=["classification", "summarization"], default="classification")
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--format", choices=["json", "csv"], default="json")
    parser.add_argument("--output", type=Path, default=None,
                        help="file di output (default: results/<task>/<split>_metrics.<format>)")
    parser.add_argument("--compare", action="store_true",
                        help="bootstrap appaiato: il primo CSV contro ciascuno degli altri "
                             "(solo summarization)")
    args = parser.parse_args()

    reference = load_clean(args.split)
    if args.compare:
        if args.task != "summarization" or len(args.predictions) < 2:
            parser.error("--compare richiede --task summarization e almeno due CSV")
        rows = compare_summaries(reference, args.predictions[0], args.predictions[1:])
        output = args.output or ROOT / "results" / args.task / f"{args.split}_bootstrap.{args.format}"
        output.parent.mkdir(parents=True, exist_ok=True)
        if args.format == "json":
            report = {"split": args.split, "comparisons": rows}
            output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        else:
            pd.DataFrame([{"split": args.split, **row} for row in rows]).to_csv(output, index=False)
        print(output)
        return
    evaluate = evaluate_summaries if args.task == "summarization" else evaluate_predictions
    reports = [{"predictions_file": path.name, **evaluate(reference, path)} for path in args.predictions]
    output = args.output or ROOT / "results" / args.task / f"{args.split}_metrics.{args.format}"
    output.parent.mkdir(parents=True, exist_ok=True)
    if args.format == "json":
        report = {"split": args.split, "models": reports}
        output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    else:
        if args.task == "classification":
            reports = [_classification_csv_row(report) for report in reports]
        pd.DataFrame([{"split": args.split, **row} for row in reports]).to_csv(output, index=False)
    print(output)


if __name__ == "__main__":
    main()
