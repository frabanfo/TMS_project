"""Extractive baselines for Task 2: Lead-k and TextRank.

- lead_k(article, k)              the first k sentences of the article
- textrank(article, k)            the k most central sentences (PageRank on a sentence graph)
- textrank(article, k, claim)     claim-biased TextRank: the random walk restarts
                                  on sentences similar to the claim
- claim                           the claim itself, no k: the score a system gets
                                  just by restating the claim

Selected sentences are always returned in article order.

Usage: k is chosen per method on validation with ROUGE-L (the main Task 2
metric); on test each method gets one k only, run once at the end.
    python -m src.summarization.extractive --split validation       # k = 1, 2, 3
    python -m src.summarization.extractive --split test --models lead --k 3
    python -m src.summarization.extractive --split test --models textrank textrank_claim --k 2
    python -m src.summarization.extractive --split test --models claim --k 1   # k is ignored

Validation ROUGE-L (results/summarization/validation_metrics.csv): best k is
3 for lead (14.24 vs 14.19 with k = 2, a near tie) and 2 for textrank (17.0)
and textrank_claim (17.6).

Predictions are written as CSV with columns claim_id, pred:
    test        results/summarization/<model>.csv
    validation  results/summarization/validation/<model>.csv
"""

import argparse

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm

from src.data import ROOT, load_clean, split_sentences

RESULTS = ROOT / "results" / "summarization"


def lead_k(article: str, k: int = 3) -> str:
    return " ".join(split_sentences(article)[:k])


def _sentence_scores(sentences: list[str], claim: str | None = None) -> np.ndarray:
    """PageRank score of each sentence; all zeros if the graph cannot be built.

    Edges are weighted by TF-IDF cosine similarity between sentences. With a
    claim, the PageRank personalization vector is the similarity of each
    sentence to the claim (biased TextRank).
    """
    docs = sentences + ([claim] if claim else [])
    try:
        tfidf = TfidfVectorizer(stop_words="english").fit_transform(docs)
    except ValueError:  # empty vocabulary, e.g. only stop words
        return np.zeros(len(sentences))

    sent_vecs = tfidf[: len(sentences)]
    sim = cosine_similarity(sent_vecs)
    np.fill_diagonal(sim, 0)
    graph = nx.from_numpy_array(sim)

    personalization = None
    if claim:
        bias = cosine_similarity(sent_vecs, tfidf[len(sentences):]).ravel()
        if bias.sum() > 0:  # otherwise fall back to plain TextRank
            personalization = dict(enumerate(bias))

    try:
        scores = nx.pagerank(graph, personalization=personalization, weight="weight")
    except nx.PowerIterationFailedConvergence:
        return np.zeros(len(sentences))
    return np.array([scores[i] for i in range(len(sentences))])


def textrank(article: str, k: int = 3, claim: str | None = None) -> str:
    """The k highest-ranked sentences, in article order.

    Ties (including the all-zero fallback) are broken by position, so in the
    worst case the result equals lead_k.
    """
    sentences = split_sentences(article)
    if len(sentences) <= k:
        return " ".join(sentences)
    scores = _sentence_scores(sentences, claim)
    top = np.sort(np.argsort(-scores, kind="stable")[:k])
    return " ".join(sentences[i] for i in top)


METHODS = {
    "lead": lambda r, k: lead_k(r.main_text, k),
    "textrank": lambda r, k: textrank(r.main_text, k),
    "textrank_claim": lambda r, k: textrank(r.main_text, k, r.claim),
    "claim": lambda r, k: r.claim,
}
K_FREE = {"claim"}  # methods without k: saved as <method>.csv


def predict(df: pd.DataFrame, ks: list[int], methods: list[str] | None = None
            ) -> dict[str, pd.DataFrame]:
    """Predictions of each method for each k: {"<method><k>": DataFrame(claim_id, pred)}.

    `methods` defaults to all of METHODS.
    """
    systems = {
        (m if m in K_FREE else f"{m}{k}"): lambda r, m=m, k=k: METHODS[m](r, k)
        for k in ks for m in (methods or METHODS)
    }

    out = {}
    for name, fn in systems.items():
        preds = [fn(r) for r in tqdm(df.itertuples(), total=len(df), desc=name)]
        out[name] = pd.DataFrame({"claim_id": df["claim_id"], "pred": preds})
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--k", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--models", nargs="+", choices=list(METHODS), default=list(METHODS))
    args = parser.parse_args()
    if args.split == "test" and len(args.k) != 1:
        parser.error("on test pass exactly one --k, chosen on validation (e.g. --k 2)")

    out_dir = RESULTS if args.split == "test" else RESULTS / args.split
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, preds in predict(load_clean(args.split), args.k, args.models).items():
        preds.to_csv(out_dir / f"{name}.csv", index=False)
        print(f"Saved {out_dir.relative_to(ROOT) / f'{name}.csv'}")


if __name__ == "__main__":
    main()
