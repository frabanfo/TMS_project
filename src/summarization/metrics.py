"""Metriche per riassunti inglesi e spiegazioni PUBHEALTH già allineati.

rougeL è l'LCS sul testo intero; rougeLsum è la variante summary-level
(LCS unione frase per frase, frasi separate con nltk) riportata da molti paper.
"""

from collections.abc import Iterable
from functools import cache

import numpy as np


BERT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
BERT_LAYER = 6
ROUGE_TYPES = ("rouge1", "rouge2", "rougeL", "rougeLsum")


@cache
def _bert_scorer():
    from bert_score import BERTScorer

    return BERTScorer(model_type=BERT_MODEL, num_layers=BERT_LAYER, lang="en")


def _check_inputs(references: list, predictions: list) -> None:
    n = len(references)
    if not n or len(predictions) != n:
        raise ValueError("Serve una predizione per ogni riferimento e almeno un esempio")
    if any(not isinstance(ref, str) or not ref.strip() for ref in references):
        raise ValueError("Ogni riferimento deve essere un testo non vuoto")
    if any(not isinstance(pred, str) for pred in predictions):
        raise ValueError("Ogni predizione deve essere un testo")


def rouge_per_example(references: Iterable[str], predictions: Iterable[str]
                      ) -> dict[str, np.ndarray]:
    """F1 di ogni tipo ROUGE per ogni esempio. Un riassunto vuoto vale zero."""
    from rouge_score.rouge_scorer import RougeScorer

    references = list(references)
    predictions = list(predictions)
    _check_inputs(references, predictions)

    rouge = RougeScorer(ROUGE_TYPES, use_stemmer=True, split_summaries=True)
    scores = {name: np.zeros(len(references)) for name in ROUGE_TYPES}
    for i, (ref, pred) in enumerate(zip(references, predictions)):
        if pred.strip():
            for name, score in rouge.score(ref, pred).items():
                scores[name][i] = score.fmeasure
    return scores


def summarization_metrics(references: Iterable[str], predictions: Iterable[str]) -> dict:
    """Media per esempio. Ogni riassunto vuoto contribuisce con zero a tutte le metriche."""
    references = list(references)
    predictions = list(predictions)
    n = len(references)
    report = {name: float(s.mean()) for name, s in rouge_per_example(references, predictions).items()}

    candidates = [pred for pred in predictions if pred.strip()]
    targets = [ref for ref, pred in zip(references, predictions) if pred.strip()]
    precision = recall = f1 = 0.0
    if candidates:
        p, r, f = _bert_scorer().score(candidates, targets, batch_size=8)
        precision = p.sum().item() / n
        recall = r.sum().item() / n
        f1 = f.sum().item() / n
    return {
        **report,
        "n_examples": n,
        "bertscore_precision": precision,
        "bertscore_recall": recall,
        "bertscore_f1": f1,
        "bertscore_model": BERT_MODEL,
        "bertscore_layer": BERT_LAYER,
    }


def paired_bootstrap(references: Iterable[str], predictions_a: Iterable[str],
                     predictions_b: Iterable[str], n_resamples: int = 1000,
                     seed: int = 0) -> dict[str, dict]:
    """Paired bootstrap of the ROUGE difference B - A (Koehn, 2004).

    Examples are resampled with replacement, the same indices for both systems.
    For each ROUGE type it returns the observed difference, the 95% percentile
    interval and `p_value`: the fraction of resamples where B does not beat A
    (one-sided). If the interval excludes zero the difference is significant at 5%.
    """
    references = list(references)
    scores_a = rouge_per_example(references, predictions_a)
    scores_b = rouge_per_example(references, predictions_b)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(references), size=(n_resamples, len(references)))

    out = {}
    for name in ROUGE_TYPES:
        diff = scores_b[name] - scores_a[name]
        resampled = diff[idx].mean(axis=1)
        low, high = np.percentile(resampled, [2.5, 97.5])
        out[name] = {
            "mean_a": float(scores_a[name].mean()),
            "mean_b": float(scores_b[name].mean()),
            "diff": float(diff.mean()),
            "ci_low": float(low),
            "ci_high": float(high),
            "p_value": float((resampled <= 0).mean()),
        }
    return out
