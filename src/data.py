"""
- load_raw()          download the parquet files from Hugging Face (cached in data/raw/)
- clean(raw)          label -1, empty claim/article, duplicates, train overlaps with val/test
- select_evidence()   the 5 article sentences most similar to the claim (sentence embeddings)
- mask_verdicts()     drop verdict sentences ("we rate", "mostly false", ...) for analysis 1
- build_processed()   the whole pipeline, writes data/processed/ (`python src/data.py`)
- load_clean(split)   read data/processed/{split}.parquet

Shared key across all files: the `claim_id` column.
"""

import re
import urllib.request
from functools import cache
from pathlib import Path

import nltk
import numpy as np
import pandas as pd
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"

HF_BASE = (
    "https://huggingface.co/datasets/ImperialCollegeLondon/health_fact/"
    "resolve/refs%2Fconvert%2Fparquet/default"
)
SPLITS = ["train", "validation", "test"]
LABELS = {0: "false", 1: "mixture", 2: "true", 3: "unproven"}

# Columns written to data/processed/{split}.parquet
CLEAN_COLUMNS = [
    "claim_id", "claim", "main_text", "explanation", "label", "label_name",
    "fact_checkers", "sources", "subjects", "date_published",
    "has_explanation", "is_news",
]

# Evidence selection (input of Task 1: claim + the k most similar sentences)
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
N_EVIDENCE = 5

# Phrases where the fact-checker states the verdict (from the exploration notebook)
VERDICT_PATTERNS = [
    r"\bwe rate\b", r"\bwe rated\b", r"\bour rating\b", r"\brating:",
    r"\bmostly (?:true|false)\b", r"\bhalf[- ]true\b", r"\bpants on fire\b",
    r"\bwe (?:find|found) (?:this|the|that) claim\b",
]
VERDICT_RE = re.compile("|".join(VERDICT_PATTERNS), flags=re.IGNORECASE)


def _download(split: str, dest: Path) -> None:
    """Download one split's parquet file from Hugging Face into `dest`."""
    url = f"{HF_BASE}/{split}/0000.parquet"
    tmp = dest.with_suffix(".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(dest)  # rename only once the download is complete


def load_raw(force_download: bool = False) -> dict[str, pd.DataFrame]:
    """Return {split: DataFrame} with the raw data.

    On first use the files are downloaded to data/raw/{split}.parquet and read
    from there afterwards. `force_download=True` downloads them again.
    """
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    raw = {}
    for split in SPLITS:
        path = DATA_RAW / f"{split}.parquet"
        if force_download or not path.exists():
            print(f"Downloading {split} from Hugging Face...")
            _download(split, path)
        raw[split] = pd.read_parquet(path)
    return raw


def is_void(series: pd.Series) -> pd.Series:
    """True where the value is missing or only whitespace."""
    return series.isna() | (series.astype(str).str.strip() == "")


def normalize(text) -> str:
    """Claim form used for comparisons: lowercase, single spaces, no trailing punctuation."""
    text = re.sub(r"\s+", " ", str(text).lower().strip())
    return text.rstrip(" .!?")


def _drop_broken(df: pd.DataFrame, report: dict) -> pd.DataFrame:
    report["initial"] = len(df)
    df = df[df["label"] != -1]
    report["after dropping label -1"] = len(df)
    df = df[~is_void(df["claim"]) & ~is_void(df["main_text"])]
    report["after dropping empty claim/article"] = len(df)
    return df


def _drop_duplicates(df: pd.DataFrame, report: dict) -> pd.DataFrame:
    """Claims repeated within the same split: keep the first occurrence."""
    df = df.drop_duplicates(subset="claim_norm", keep="first")
    report["after dropping duplicates"] = len(df)
    return df


def _drop_overlaps(out: dict[str, pd.DataFrame], reports: dict) -> None:
    """Remove from train the claims that also appear in validation or test.

    They are removed from train, not from test, so the test set stays the one
    used in the papers. Validation and test are unchanged: the step is still
    recorded for them so the report has the same rows for every split.
    """
    eval_claims = set(out["validation"]["claim_norm"]) | set(out["test"]["claim_norm"])
    out["train"] = out["train"][~out["train"]["claim_norm"].isin(eval_claims)]
    for s in SPLITS:
        reports[s]["after dropping overlaps with val/test"] = len(out[s])


def clean(raw: dict[str, pd.DataFrame], save_report: bool = True) -> dict[str, pd.DataFrame]:
    """Apply the cleaning rules to every split.

    Adds the columns `label_name`, `has_explanation` (needed to filter rows for
    summarization) and `is_news` (row without a fact-checker). With
    `save_report=True` it writes the row count after each step to
    data/processed/cleaning_report.csv.
    """
    reports = {s: {} for s in SPLITS}
    out = {}
    for s in SPLITS:
        df = raw[s].copy()
        df["claim_norm"] = df["claim"].map(normalize)
        df = _drop_broken(df, reports[s])
        out[s] = _drop_duplicates(df, reports[s])

    _drop_overlaps(out, reports)

    for s in SPLITS:
        df = out[s].reset_index(drop=True)
        df["label_name"] = df["label"].map(LABELS)
        df["has_explanation"] = ~is_void(df["explanation"])
        df["is_news"] = is_void(df["fact_checkers"])
        out[s] = df[CLEAN_COLUMNS]

    report = pd.DataFrame(reports)  # rows = steps, columns = splits
    print(report)

    if save_report:
        DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
        report.to_csv(DATA_PROCESSED / "cleaning_report.csv")
    return out


@cache
def _ensure_punkt() -> None:
    """Download the nltk sentence tokenizer the first time it is needed."""
    try:
        nltk.data.find("tokenizers/punkt_tab")
    except LookupError:
        nltk.download("punkt_tab", quiet=True)


@cache
def _embedding_model(name: str):
    from sentence_transformers import SentenceTransformer  # slow import: only when needed

    return SentenceTransformer(name)


def split_sentences(text: str) -> list[str]:
    _ensure_punkt()
    return [s.strip() for s in nltk.sent_tokenize(str(text)) if s.strip()]


def select_evidence(
    df: pd.DataFrame,
    k: int = N_EVIDENCE,
    model_name: str = EMBEDDING_MODEL,
    chunk_size: int = 1000,
) -> pd.Series:
    """For each row, the k article sentences most similar to the claim.

    Similarity is the cosine between sentence embeddings of the claim and of
    each sentence of `main_text`. The chosen sentences are joined in the order
    they appear in the article, so the evidence reads as a short text.
    Articles with fewer than k sentences are kept whole.

    Verdict sentences ("we rate this claim false") are not removed here: they
    are masked afterwards by mask_verdicts(), so the evidence with and without
    masking contains the same sentences.

    Returns a Series named `evidence` with the same index as `df`.
    """
    model = _embedding_model(model_name)
    evidence = []
    # Chunks of articles keep memory bounded (~385k sentences in total).
    for start in tqdm(range(0, len(df), chunk_size), desc="evidence", unit="chunk"):
        chunk = df.iloc[start:start + chunk_size]
        sentences = [split_sentences(t) for t in chunk["main_text"]]
        flat = [s for sents in sentences for s in sents]
        sent_emb = model.encode(flat, normalize_embeddings=True, convert_to_numpy=True)
        claim_emb = model.encode(chunk["claim"].tolist(), normalize_embeddings=True,
                                 convert_to_numpy=True)

        offset = 0
        for sents, claim_vec in zip(sentences, claim_emb):
            scores = sent_emb[offset:offset + len(sents)] @ claim_vec
            offset += len(sents)
            top = np.sort(np.argsort(-scores, kind="stable")[:k])  # back to article order
            evidence.append(" ".join(sents[i] for i in top))

    return pd.Series(evidence, index=df.index, name="evidence")


def has_verdict(text: str) -> bool:
    """True if the text contains a verdict phrase ("we rate", "mostly false", ...)."""
    return bool(VERDICT_RE.search(str(text)))


def mask_verdicts(texts: pd.Series, placeholder: str = "") -> pd.Series:
    """Remove the sentences that state the verdict, for analysis 1.

    The whole sentence goes, not just the matched phrase: in "We rate this
    claim Mostly False" removing "we rate" would still leave "Mostly False".
    By default the sentence is dropped rather than replaced by a token, because
    a visible placeholder would itself tell the model "a verdict was here".
    Pass `placeholder` (e.g. "[VERDICT]") to replace it instead.

    Works on any text column: `evidence` or `main_text`.
    """
    def _mask(text: str) -> str:
        kept = [placeholder if has_verdict(s) else s for s in split_sentences(text)]
        return " ".join(s for s in kept if s)

    return texts.map(_mask)


def build_processed() -> dict[str, pd.DataFrame]:
    """Full pipeline: download, clean, select evidence, save data/processed/."""
    out = clean(load_raw())
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    for s in SPLITS:
        print(f"Selecting evidence for {s}...")
        out[s]["evidence"] = select_evidence(out[s])
        out[s]["evidence_masked"] = mask_verdicts(out[s]["evidence"])
        out[s].to_parquet(DATA_PROCESSED / f"{s}.parquet", index=False)
        print(f"Saved data/processed/{s}.parquet ({len(out[s])} rows)")
    return out


def load_clean(split: str) -> pd.DataFrame:
    """Read the cleaned split from data/processed/{split}.parquet."""
    if split not in SPLITS:
        raise ValueError(f"Unknown split {split!r}: choose from {SPLITS}")
    path = DATA_PROCESSED / f"{split}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run `python src/data.py` first")
    return pd.read_parquet(path)


if __name__ == "__main__":
    build_processed()
