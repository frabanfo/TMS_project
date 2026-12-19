"""Extractive oracle for Task 2: an upper bound, not a system (it reads the gold explanation).

For each claim, take the article sentence with the highest ROUGE-L against the
journalist's explanation (k = 1), then greedily add the sentence that gives the
best pair (k = 2). Selected sentences are returned in article order. The score
says how much ROUGE-L can be reached at most by copying from the article.

    python -m src.summarization.oracle            # validation and test

Writes results/summarization/extractive_oracle.csv (split, k, ROUGE means).
"""

import argparse

import pandas as pd
from rouge_score.rouge_scorer import RougeScorer
from tqdm import tqdm

from src.data import ROOT, load_clean, split_sentences
from src.summarization.metrics import rouge_per_example

OUTPUT = ROOT / "results" / "summarization" / "extractive_oracle.csv"


def oracle(article: str, reference: str, k: int, scorer: RougeScorer) -> str:
    """Greedy selection of up to k sentences maximizing ROUGE-L F1 against the reference."""
    sentences = split_sentences(article)
    chosen: list[int] = []
    best = 0.0
    for _ in range(min(k, len(sentences))):
        candidates = {
            i: scorer.score(
                reference, " ".join(sentences[j] for j in sorted(chosen + [i]))
            )["rougeL"].fmeasure
            for i in range(len(sentences))
            if i not in chosen
        }
        i, score = max(candidates.items(), key=lambda item: item[1])
        if chosen and score <= best:  # stop if no sentence improves the selection
            break
        chosen.append(i)
        best = score
    return " ".join(sentences[i] for i in sorted(chosen))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--splits", nargs="+", default=["validation", "test"])
    parser.add_argument("--k", type=int, nargs="+", default=[1, 2])
    args = parser.parse_args()

    scorer = RougeScorer(["rougeL"], use_stemmer=True)
    rows = []
    for split in args.splits:
        df = load_clean(split)
        for k in args.k:
            preds = [
                oracle(r.main_text, r.explanation, k, scorer)
                for r in tqdm(df.itertuples(), total=len(df), desc=f"{split} k={k}")
            ]
            scores = rouge_per_example(df["explanation"], preds)
            rows.append(
                {
                    "split": split,
                    "k": k,
                    **{name: float(s.mean()) for name, s in scores.items()},
                    "n_examples": len(df),
                }
            )
            print(rows[-1])

    pd.DataFrame(rows).to_csv(OUTPUT, index=False)
    print(f"Saved {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
