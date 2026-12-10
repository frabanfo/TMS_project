"""Metriche per riassunti inglesi e spiegazioni PUBHEALTH già allineati."""

from collections.abc import Iterable
from functools import cache


BERT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
BERT_LAYER = 6
ROUGE_TYPES = ("rouge1", "rouge2", "rougeL")


@cache
def _bert_scorer():
    from bert_score import BERTScorer

    return BERTScorer(model_type=BERT_MODEL, num_layers=BERT_LAYER, lang="en")


def summarization_metrics(references: Iterable[str], predictions: Iterable[str]) -> dict:
    """Media per esempio. Ogni riassunto vuoto contribuisce con zero a tutte le metriche."""
    from rouge_score.rouge_scorer import RougeScorer

    references = list(references)
    predictions = list(predictions)
    n = len(references)
    if not n or len(predictions) != n:
        raise ValueError("Serve una predizione per ogni riferimento e almeno un esempio")
    if any(not isinstance(ref, str) or not ref.strip() for ref in references):
        raise ValueError("Ogni riferimento deve essere un testo non vuoto")
    if any(not isinstance(pred, str) for pred in predictions):
        raise ValueError("Ogni predizione deve essere un testo")

    rouge = RougeScorer(ROUGE_TYPES, use_stemmer=True)
    totals = dict.fromkeys(ROUGE_TYPES, 0.0)
    candidates = []
    targets = []
    for ref, pred in zip(references, predictions):
        if pred.strip():
            candidates.append(pred)
            targets.append(ref)
            for name, score in rouge.score(ref, pred).items():
                totals[name] += score.fmeasure

    report = {name: total / n for name, total in totals.items()}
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
