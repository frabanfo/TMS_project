"""Qualitative analysis of generated explanations (Task 2) and the human-evaluation sheet.

Three outputs, for one predictions file (default: BART on test):

- flags on every test claim: cheap automatic signals of the failure modes seen
  when reading the outputs. They are candidates for the manual reading, not a
  verdict: precision is checked by hand on the sample.
    copies_claim     the prediction is (almost) the claim: ROUGE-L F1 >= 0.8
    claim_as_true    the "What's true:" part of a Snopes-style template restates
                     the claim (ROUGE-L recall of the claim >= 0.7). On a false or
                     unproven claim this states the opposite of the verdict
    snopes_template  "What's true" / "What's false" anywhere in the prediction
    boilerplate      contains a 4-gram that the model repeats far more than the
                     journalists do (see boilerplate_ngrams)
    question         ends with "?": a headline, not an explanation
- a sample stratified by label, with claim, gold and prediction side by side
  and empty columns for the manual reading (verdict, generic, claim_copy,
  hallucination, noisy_gold, notes);
- the sheet for the human evaluation (50 claims x 3 annotators, 1-5 scales):
  the same claims in random order, with the verdict, the article and the
  prediction only. No gold and no flags, so annotators are not anchored.

    python -m src.summarization.qualitative
    python -m src.summarization.qualitative --predictions results/summarization/claim.csv

The sample and the sheet are annotated by hand, so they are not overwritten
once they exist. --force redraws both and wipes their annotations: to rebuild
only one, delete that file and run again. Written to
results/summarization/qualitative/:
    flags_<model>.csv          one row per test claim
    flag_rates_<model>.csv     share of each flag by label
    boilerplate_<model>.csv    the repeated 4-grams behind the boilerplate flag
    sample_<model>.csv         the stratified sample, for the manual reading
    human_eval_<model>.csv     the sheet for the annotators
"""

import argparse
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from rouge_score.rouge_scorer import RougeScorer

from src.data import ROOT, load_clean

RESULTS = ROOT / "results" / "summarization"
OUT_DIR = RESULTS / "qualitative"
SEED = 42

# Unproven and mixture are oversampled: proportional quotas (24/16/8/2) would
# leave 2 unproven claims, too few to say anything about them. Rates on the
# sample are therefore reported per label, never pooled.
QUOTAS = {"true": 16, "false": 16, "mixture": 10, "unproven": 8}

COPY_THRESHOLD = 0.8        # ROUGE-L F1 between claim and prediction
CLAIM_AS_TRUE_THRESHOLD = 0.7   # ROUGE-L recall of the claim inside "What's true:"
BOILERPLATE_MIN_SHARE = 0.02    # 4-gram in at least 2% of the predictions...
BOILERPLATE_MIN_RATIO = 3.0     # ...and at least 3 times as frequent as in the gold

TRUE_PART = re.compile(r"what'?s true:?(.*?)(?=what'?s (?:false|undetermined|unknown)|$)",
                       flags=re.IGNORECASE | re.DOTALL)
TEMPLATE = re.compile(r"what'?s (?:true|false)", flags=re.IGNORECASE)

MANUAL_COLUMNS = ["verdict", "generic", "claim_copy", "hallucination", "noisy_gold", "notes"]
HUMAN_COLUMNS = ["coherence", "faithfulness", "usefulness", "notes"]


def _rouge_l(references: list[str], predictions: list[str]) -> np.ndarray:
    """(precision, recall, F1) of ROUGE-L for each pair; zeros for an empty text."""
    scorer = RougeScorer(["rougeL"], use_stemmer=True)
    out = np.zeros((len(references), 3))
    for i, (ref, pred) in enumerate(zip(references, predictions)):
        if ref.strip() and pred.strip():
            s = scorer.score(ref, pred)["rougeL"]
            out[i] = s.precision, s.recall, s.fmeasure
    return out


def _four_grams(text: str) -> set[tuple[str, ...]]:
    words = re.findall(r"[a-z']+", text.lower())
    return {tuple(words[i:i + 4]) for i in range(len(words) - 3)}


def boilerplate_ngrams(predictions: list[str], references: list[str]) -> pd.DataFrame:
    """4-grams the model repeats much more than the journalists.

    Document frequency in the predictions must be at least BOILERPLATE_MIN_SHARE
    of the claims and BOILERPLATE_MIN_RATIO times the one in the gold (+1, so a
    4-gram absent from the gold is not an infinite ratio). Topic phrases that the
    gold uses as often ("in the united states") do not pass the ratio.
    """
    pred_df = Counter(g for text in predictions for g in _four_grams(text))
    gold_df = Counter(g for text in references for g in _four_grams(text))
    min_count = BOILERPLATE_MIN_SHARE * len(predictions)
    rows = [{"ngram": " ".join(g), "in_predictions": n, "in_gold": gold_df[g]}
            for g, n in pred_df.items()
            if n >= min_count and n >= BOILERPLATE_MIN_RATIO * (gold_df[g] + 1)]
    columns = ["ngram", "in_predictions", "in_gold"]
    return pd.DataFrame(rows, columns=columns).sort_values("in_predictions", ascending=False,
                                                          ignore_index=True)


def compute_flags(rows: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Automatic flags for each row of claim, explanation, pred; also the boilerplate table."""
    claims = rows["claim"].tolist()
    preds = rows["pred"].fillna("").tolist()

    claim_vs_pred = _rouge_l(claims, preds)
    true_parts = [m.group(1) if (m := TRUE_PART.search(p)) else "" for p in preds]
    claim_in_true = _rouge_l(claims, true_parts)[:, 1]

    boilerplate = boilerplate_ngrams(preds, rows["explanation"].tolist())
    phrases = set(boilerplate["ngram"])

    flags = pd.DataFrame({
        "claim_id": rows["claim_id"].to_numpy(),
        "label_name": rows["label_name"].to_numpy(),
        "rougeL_claim": claim_vs_pred[:, 2].round(3),
        "rougeL_gold": _rouge_l(rows["explanation"].tolist(), preds)[:, 2].round(3),
        "copies_claim": claim_vs_pred[:, 2] >= COPY_THRESHOLD,
        "claim_as_true": claim_in_true >= CLAIM_AS_TRUE_THRESHOLD,
        "snopes_template": [bool(TEMPLATE.search(p)) for p in preds],
        "boilerplate": [any(" ".join(g) in phrases for g in _four_grams(p)) for p in preds],
        "question": [p.strip().endswith("?") for p in preds],
    })
    return flags, boilerplate


def flag_rates(flags: pd.DataFrame) -> pd.DataFrame:
    """Share of claims with each flag, by label and overall."""
    names = ["copies_claim", "claim_as_true", "snopes_template", "boilerplate", "question"]
    by_label = flags.groupby("label_name")[names].mean()
    by_label.loc["all"] = flags[names].mean()
    counts = flags["label_name"].value_counts()
    by_label["n"] = [counts.get(label, len(flags)) for label in by_label.index]
    return by_label.round(3).reset_index()


def draw_sample(rows: pd.DataFrame, quotas: dict[str, int] = QUOTAS, seed: int = SEED
                ) -> pd.DataFrame:
    """Random claims within each label, QUOTAS per label, sorted by label then claim_id."""
    parts = [rows[rows["label_name"] == label].sample(n, random_state=seed)
             for label, n in quotas.items()]
    return pd.concat(parts).sort_values(["label_name", "claim_id"], ignore_index=True)


def human_eval_sheet(sample: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    """The sample in random order, with what annotators need and nothing else."""
    sheet = sample.sample(frac=1, random_state=seed).reset_index(drop=True)
    sheet.insert(0, "item", range(1, len(sheet) + 1))
    sheet = sheet[["item", "claim_id", "claim", "label_name", "main_text", "pred"]]
    return sheet.assign(**{c: "" for c in HUMAN_COLUMNS})


def _load_rows(predictions: Path, split: str) -> pd.DataFrame:
    ref = load_clean(split)
    ref = ref[ref["has_explanation"]]
    pred = pd.read_csv(predictions, usecols=["claim_id", "pred"], dtype={"claim_id": str})
    rows = ref.merge(pred, on="claim_id", how="inner", validate="one_to_one")
    if len(rows) != len(ref):
        raise ValueError(f"{predictions}: {len(ref) - len(rows)} claims without a prediction")
    rows["pred"] = rows["pred"].fillna("")
    return rows


def _write_once(df: pd.DataFrame, path: Path, force: bool, encoding: str = "utf-8") -> None:
    if path.exists() and not force:
        print(f"{path.relative_to(ROOT)} exists: kept (it may hold annotations; --force redraws)")
        return
    df.to_csv(path, index=False, encoding=encoding)
    print(f"Wrote {path.relative_to(ROOT)} ({len(df)} rows)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--predictions", type=Path, default=RESULTS / "bart.csv")
    parser.add_argument("--split", default="test", choices=["validation", "test"])
    parser.add_argument("--force", action="store_true",
                        help="redraw sample and human-evaluation sheet even if they exist")
    args = parser.parse_args()

    model = args.predictions.stem
    rows = _load_rows(args.predictions, args.split)
    flags, boilerplate = compute_flags(rows)
    rates = flag_rates(flags)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    flags.to_csv(OUT_DIR / f"flags_{model}.csv", index=False)
    rates.to_csv(OUT_DIR / f"flag_rates_{model}.csv", index=False)
    boilerplate.to_csv(OUT_DIR / f"boilerplate_{model}.csv", index=False)
    print(rates.to_string(index=False))
    print(f"\n{len(boilerplate)} boilerplate 4-grams, top 10:")
    print(boilerplate.head(10).to_string(index=False))

    sample = draw_sample(rows).merge(flags.drop(columns="label_name"), on="claim_id")
    side_by_side = sample[["claim_id", "label_name", "is_news", "claim", "explanation", "pred",
                           "rougeL_gold", "rougeL_claim", "copies_claim", "claim_as_true",
                           "snopes_template", "boilerplate", "question"]]
    _write_once(side_by_side.assign(**{c: "" for c in MANUAL_COLUMNS}),
                OUT_DIR / f"sample_{model}.csv", args.force)
    # utf-8-sig: annotators open it in Excel, which reads plain UTF-8 as cp1252
    _write_once(human_eval_sheet(sample), OUT_DIR / f"human_eval_{model}.csv", args.force,
                encoding="utf-8-sig")


if __name__ == "__main__":
    main()
