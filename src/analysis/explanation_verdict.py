"""Analysis 2: can the verdict be recovered from an explanation?

A TF-IDF + Logistic Regression classifier is trained on the journalists'
explanations of train (text -> label), with C chosen on the validation
explanations by macro-F1. It is then applied, unchanged, to the test
explanations of each system. If it recovers the right verdict, the explanation
is consistent with the label.

    python -m src.analysis.explanation_verdict
    python -m src.metrics results/analysis/explanation_verdict/*.csv --split test \
        --format csv --output results/analysis/explanation_verdict_test_metrics.csv

Systems (test predictions of Task 2, results/summarization/<name>.csv):
    gold             the journalists' explanations: the ceiling
    claim            the claim itself: how much of the verdict the claim alone
                     gives away (the shortcut of analysis 1, seen from Task 2)
    lead3, textrank2, textrank_claim2, bart

Outputs, in the classification format of src/metrics.py (claim_id, pred with
pred the numeric label):
    results/analysis/explanation_verdict/<system>.csv
and results/analysis/explanation_verdict_agreement.csv: for each system, the
share of claims where the verdict read from its explanation equals the one
read from the gold explanation (does the explanation "say" what the
journalist's says, right or wrong).
results/analysis/explanation_verdict_bootstrap.csv: paired bootstrap of the
macro-F1 and of the F1 of `false`, BART against every other system.

The TF-IDF settings are the ones of Task 1 (src/classification): word 1-2
grams, sublinear tf, no stop-word list (it would drop "no", "not").
"""

import argparse
import warnings

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline

from src.data import ROOT, load_clean

SUMMARIES = ROOT / "results" / "summarization"
OUT_DIR = ROOT / "results" / "analysis" / "explanation_verdict"
AGREEMENT = ROOT / "results" / "analysis" / "explanation_verdict_agreement.csv"
BOOTSTRAP = ROOT / "results" / "analysis" / "explanation_verdict_bootstrap.csv"
SYSTEMS = ["claim", "lead3", "textrank2", "textrank_claim2", "bart"]
REFERENCE_SYSTEM = "bart"
FALSE_LABEL = 0
C_GRID = [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30]
SEED = 42

# scikit-learn >= 1.10 prefers alpha = 1/C; C is kept, as in Task 1, because
# alpha does not exist in older versions (requirements: scikit-learn>=1.3).
warnings.filterwarnings("ignore", message="'C' was deprecated", category=FutureWarning)


def make_classifier(C: float) -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2, max_df=0.9,
                                  sublinear_tf=True)),
        ("clf", LogisticRegression(C=C, class_weight="balanced", max_iter=3000,
                                   random_state=SEED)),
    ])


def fit_on_gold() -> Pipeline:
    """Train on gold explanations of train; C by macro-F1 on gold explanations of validation."""
    train = load_clean("train")
    train = train[train["has_explanation"]]
    val = load_clean("validation")
    val = val[val["has_explanation"]]

    best_C, best_f1, best_model = None, -1.0, None
    for C in C_GRID:
        model = make_classifier(C).fit(train["explanation"], train["label"])
        f1 = f1_score(val["label"], model.predict(val["explanation"]), average="macro")
        print(f"  C={C:<5} macro-F1 val = {f1:.3f}")
        if f1 > best_f1:  # ties go to the smaller C, seen first
            best_C, best_f1, best_model = C, f1, model
    if best_C in (C_GRID[0], C_GRID[-1]):
        print("  warning: best C is on the edge of the grid")
    print(f"  -> C = {best_C} (macro-F1 val = {best_f1:.3f})")
    return best_model


def _scores(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "macro_f1": f1_score(y_true, y_pred, labels=[0, 1, 2, 3], average="macro",
                             zero_division=0),
        "f1_false": f1_score(y_true, y_pred, labels=[FALSE_LABEL], average="macro",
                             zero_division=0),
    }


def paired_bootstrap(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray,
                     n_resamples: int = 1000, seed: int = 0) -> dict[str, dict]:
    """Paired bootstrap of B - A on macro-F1 and F1 of `false` (Koehn, 2004).

    Same resampled claims for both systems. Returns the observed difference,
    the 95% percentile interval and the one-sided p-value (share of resamples
    where B does not beat A), as in src.summarization.metrics.paired_bootstrap.
    """
    rng = np.random.default_rng(seed)
    observed_a, observed_b = _scores(y_true, pred_a), _scores(y_true, pred_b)
    diffs = {name: [] for name in observed_a}
    for _ in range(n_resamples):
        idx = rng.integers(0, len(y_true), size=len(y_true))
        a, b = _scores(y_true[idx], pred_a[idx]), _scores(y_true[idx], pred_b[idx])
        for name in diffs:
            diffs[name].append(b[name] - a[name])
    out = {}
    for name, values in diffs.items():
        low, high = np.percentile(values, [2.5, 97.5])
        out[name] = {"value_a": observed_a[name], "value_b": observed_b[name],
                     "diff": observed_b[name] - observed_a[name],
                     "ci_low": float(low), "ci_high": float(high),
                     "p_value": float((np.array(values) <= 0).mean())}
    return out


def system_texts(test: pd.DataFrame, system: str) -> pd.Series:
    """Explanation text of `system` for each test claim, aligned with `test`."""
    if system == "gold":
        return test["explanation"]
    pred = pd.read_csv(SUMMARIES / f"{system}.csv", dtype={"claim_id": str},
                       keep_default_na=False)
    texts = test[["claim_id"]].merge(pred, on="claim_id", how="left", validate="one_to_one")
    if texts["pred"].isna().any():
        raise ValueError(f"{system}: {texts['pred'].isna().sum()} test claims without a prediction")
    return texts["pred"].set_axis(test.index)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--systems", nargs="+", default=SYSTEMS)
    args = parser.parse_args()

    print("Classifier on gold explanations:")
    model = fit_on_gold()

    test = load_clean("test")
    test = test[test["has_explanation"]].reset_index(drop=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    verdicts = {}
    for system in ["gold", *args.systems]:
        verdicts[system] = model.predict(system_texts(test, system))
        path = OUT_DIR / f"{system}.csv"
        pd.DataFrame({"claim_id": test["claim_id"], "pred": verdicts[system]}).to_csv(path,
                                                                                    index=False)
        print(f"Wrote {path.relative_to(ROOT)}")

    agreement = pd.DataFrame([
        {"system": system,
         "same_verdict_as_gold_explanation": float((verdicts[system] == verdicts["gold"]).mean()),
         "n": len(test)}
        for system in args.systems
    ])
    agreement.to_csv(AGREEMENT, index=False)
    print(agreement.round(3).to_string(index=False))

    if REFERENCE_SYSTEM in verdicts:
        y_true = test["label"].to_numpy()
        rows = [{"system_a": REFERENCE_SYSTEM, "system_b": other, "metric": metric, **stats}
                for other in verdicts if other != REFERENCE_SYSTEM
                for metric, stats in paired_bootstrap(y_true, verdicts[REFERENCE_SYSTEM],
                                                      verdicts[other]).items()]
        bootstrap = pd.DataFrame(rows)
        bootstrap.to_csv(BOOTSTRAP, index=False)
        print(bootstrap.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
