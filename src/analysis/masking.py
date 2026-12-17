"""Audit dei filtri e prova di sensibilità su validation: python -m src.analysis.masking."""

from collections import Counter

import numpy as np
import pandas as pd

from src.data import DATA_PROCESSED, MASK_MODES, ROOT, load_clean, mask_sentence, split_sentences
from src.metrics import classification_metrics


def audit(frame, split):
    """Conta gli interventi effettivi, ignorando il solo riordino degli spazi."""
    groups = frame.evidence.map(split_sentences)
    coverage, edits = [], []
    versions = {}
    for mode in MASK_MODES:
        changed, dropped, masked = [], [], []
        reasons = Counter()
        for claim_id, sentences in zip(frame.claim_id, groups):
            kept = []
            touched = False
            for sentence in sentences:
                text, reason = mask_sentence(sentence, mode)
                if text:
                    kept.append(text)
                if reason:
                    touched = True
                    reasons[reason] += 1
                    edits.append((mode, claim_id, reason, sentence, text))
            changed.append(touched)
            dropped.append(len(sentences) - len(kept))
            masked.append(" ".join(kept))

        versions[mode] = masked
        news = frame.is_news.to_numpy(dtype=bool)
        coverage.append(dict(
            split=split, mode=mode, rows=len(frame), changed=sum(changed),
            news_rows=news.sum(), news_changed=np.count_nonzero(news & changed),
            fact_check_rows=(~news).sum(), fact_check_changed=np.count_nonzero(~news & changed),
            rows_with_drops=np.count_nonzero(dropped), dropped_sentences=sum(dropped),
            empty=masked.count(""), original=reasons["original"], direct=reasons["direct"],
            heading=reasons["heading"], indirect=reasons["indirect"],
        ))
        if mode == "aggressive":
            versions["drop_counts"] = dropped
    if versions["original"] != frame.evidence_masked.tolist():
        raise ValueError(f"{split}: il filtro originale non riproduce evidence_masked")
    review = pd.DataFrame(edits, columns=["mode", "claim_id", "reason", "before", "after"])
    return groups, versions, coverage, review


def random_drop(groups, counts, seed):
    """Stesse righe e stesso numero di frasi tolte, posizioni casuali."""
    rng = np.random.default_rng(seed)
    texts = []
    for sentences, n in zip(groups, counts):
        removed = set(rng.choice(len(sentences), n, replace=False)) if n else set()
        texts.append(" ".join(s for i, s in enumerate(sentences) if i not in removed))
    return texts


def sensitivity(train, val, groups, versions):
    """Modello fisso, addestrato sui testi originali. Cambia solo l'input di validation."""
    from src.classification.classification import CLASSIFIERS, make_tfidf_pipeline

    # Stesso C della baseline tfidf_lr con evidenza intera, nessuna nuova ricerca.
    model = make_tfidf_pipeline("evidence", CLASSIFIERS["tfidf_lr"](0.1))
    model.fit(train, train.label)
    original_pred = model.predict(val)
    rows = []

    def score(mode, texts, seed=None):
        pred = model.predict(val.assign(evidence=texts))
        metrics = classification_metrics(val.label, pred)
        rows.append(dict(mode=mode, seed=seed, changed_predictions=int((pred != original_pred).sum()),
                         macro_f1=metrics["macro_f1"], accuracy=metrics["accuracy"]))

    score("unmasked", val.evidence)
    for mode in MASK_MODES:
        score(mode, versions[mode])
    for seed in range(10):
        score("random", random_drop(groups, versions["drop_counts"], seed), seed)
    return pd.DataFrame(rows).astype({"seed": "Int64"})


def main():
    out = ROOT / "results" / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    train, val = load_clean("train"), load_clean("validation")
    coverage = []
    for split, frame in [("train", train), ("validation", val)]:
        groups, versions, stats, review = audit(frame, split)
        coverage.extend(stats)
        review.to_csv(DATA_PROCESSED / f"masking_review_{split}.csv", index=False)
        if split == "validation":
            scores = sensitivity(train, val, groups, versions)
            scores.to_csv(out / "masking_sensitivity.csv", index=False)
            print(scores.to_string(index=False))
    table = pd.DataFrame(coverage)
    table.to_csv(out / "masking_coverage.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
