"""Confronti appaiati di PubMedBERT dai CSV salvati: python -m src.analysis.compare_masking."""

import numpy as np
import pandas as pd

from src.data import LABELS, ROOT, load_clean
from src.metrics import classification_metrics

ANALYSIS = ROOT / "results" / "analysis"
CLASSIFICATION = ROOT / "results" / "classification"


def paired_delta_ci(gold, baseline, masked, repeats=10000, seed=42):
    """Bootstrap percentile della differenza di macro-F1, stesse righe per i due modelli."""
    k = len(LABELS)
    # Campionare le frequenze delle triple equivale a ricampionare i claim con rimpiazzo.
    counts = np.zeros((k, k, k), dtype=int)
    np.add.at(counts, (gold, baseline, masked), 1)
    rng = np.random.default_rng(seed)
    draws = rng.multinomial(len(gold), counts.ravel() / len(gold), size=repeats)
    joint = draws.reshape(repeats, k, k, k)

    def macro(cm):
        total = cm.sum(axis=1) + cm.sum(axis=2)
        tp = cm.diagonal(axis1=1, axis2=2)
        return np.divide(2 * tp, total, out=np.zeros_like(total, dtype=float), where=total > 0).mean(axis=1)

    delta = macro(joint.sum(axis=2)) - macro(joint.sum(axis=3))
    return np.quantile(delta, [0.025, 0.975])


def aligned(path, ids):
    df = pd.read_csv(path, dtype={"claim_id": str}).set_index("claim_id")
    if not df.index.is_unique or len(df) != len(ids) or set(df.index) != set(ids):
        raise ValueError(f"{path}: claim_id diversi da quelli dello split")
    return df.loc[ids]


def main():
    rows = []
    for split, training in [("validation", "fixed"), ("test", "retrained")]:
        df = load_clean(split)
        gold = df.label.to_numpy(dtype=int)
        if training == "fixed":
            scores = aligned(ANALYSIS / "pubmedbert_masking_validation.csv", df.claim_id)
        else:
            scores = {}
            for mode in ["unmasked", "aggressive", "extended"]:
                suffix = "" if mode == "unmasked" else f"_masked_{mode}"
                path = CLASSIFICATION / f"pubmedbert__claim_evidence{suffix}.csv"
                if mode != "unmasked" and not path.exists():
                    print(f"{mode}: test non ancora disponibile")
                    continue
                scores[mode] = aligned(path, df.claim_id)["pred"]
        baseline = scores["unmasked"].to_numpy(dtype=int)
        ref = classification_metrics(gold, baseline)
        for mode in ["unmasked", "aggressive", "extended"]:
            if mode not in scores:
                continue
            pred = scores[mode].to_numpy(dtype=int)
            report = classification_metrics(gold, pred)
            low, high = paired_delta_ci(gold, baseline, pred)
            rows.append(dict(split=split, training=training, mode=mode, n=len(gold),
                             macro_f1=report["macro_f1"], accuracy=report["accuracy"],
                             delta_macro_f1=report["macro_f1"] - ref["macro_f1"],
                             ci_low=low, ci_high=high, changed_predictions=(pred != baseline).sum(),
                             **{f"f1_{c}": v for c, v in report["f1_per_class"].items()}))
    table = pd.DataFrame(rows)
    table.to_csv(ANALYSIS / "pubmedbert_masking_comparison.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
