"""BART-base fine-tuned to generate the explanation from claim + article (Task 2).

The input is the pair (claim, main_text): the claim always fits, the article is
cut to fill MAX_SOURCE_TOKENS. Targets are truncated to MAX_TARGET_TOKENS.

    python -m src.summarization.bart train                      # best epoch by val ROUGE-L
    python -m src.summarization.bart predict --split validation # grid of generation settings
    python -m src.summarization.bart predict --split test --max-length 256 --length-penalty 1.0

Variants (docs/esperimenti_bart.md), each trained and selected on its own:
    --input headtail        keep the start and the last TAIL_TOKENS of a long
                            article instead of cutting its end
    --label-conditioned     the verdict is written before the claim. Training and
                            the validation of each epoch use the gold label; at
                            predict time pass --labels gold (oracle: the ceiling)
                            or --labels <csv> with Task 1 predictions (claim_id, pred)
    --min-target-words N    drop train examples whose gold explanation is shorter
                            than N words (validation and test are untouched)

    python -m src.summarization.bart train --input headtail
    python -m src.summarization.bart predict --model bart_headtail --split validation
    python -m src.summarization.bart train --label-conditioned
    python -m src.summarization.bart predict --model bart_label --labels gold --split validation

The model name encodes the variant (bart, bart_headtail, bart_label, bart_min15,
bart_headtail_label, ...). The original model "bart" lives in models/bart-base/best,
every other one in models/<name>/best (not versioned), next to bart_variant.json
with the settings it was trained with; predict reads them from there.

Generation settings are chosen on validation; on test only one setting is
allowed, run once at the end. Predictions are CSV with columns claim_id, pred:
    test        results/summarization/<name>.csv
    validation  results/summarization/validation/<name>_len<L>_lp<P>.csv
where <name> gets _oracle (gold labels) or _pred (Task 1 labels) for a
label-conditioned model.
"""

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from tqdm import tqdm

from src.data import LABELS, ROOT, load_clean
from src.summarization.metrics import rouge_per_example

RESULTS = ROOT / "results" / "summarization"
MODEL_NAME = "facebook/bart-base"
MODELS = ROOT / "models"
VARIANT_FILE = "bart_variant.json"
MAX_SOURCE_TOKENS = 1024
MAX_TARGET_TOKENS = 256
TAIL_TOKENS = 400       # headtail: tokens kept from the end of a long article
NUM_BEAMS = 4
NO_REPEAT_NGRAM = 3
SEED = 42
INPUT_MODES = ("truncate", "headtail")


def _device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def model_name(input_mode: str = "truncate", label_conditioned: bool = False,
               min_target_words: int = 0) -> str:
    """bart for the original settings, otherwise bart_<what changes>."""
    parts = ["bart"]
    if input_mode != "truncate":
        parts.append(input_mode)
    if label_conditioned:
        parts.append("label")
    if min_target_words:
        parts.append(f"min{min_target_words}")
    return "_".join(parts)


def model_dir(name: str) -> Path:
    """Folder of the trained model; the original one keeps its old path."""
    return MODELS / ("bart-base" if name == "bart" else name)


def _first_segments(df: pd.DataFrame, labels: list[str] | None) -> list[str]:
    """The claim, with the verdict written before it for a label-conditioned model."""
    if labels is None:
        return df["claim"].tolist()
    return [f"verdict: {label} | {claim}" for label, claim in zip(labels, df["claim"])]


def _pair_template(tokenizer) -> tuple[list[int], list[int], list[int]]:
    """Special tokens the tokenizer puts before, between and after a pair of texts.

    Read from the tokenizer itself (for BART: <s> A </s></s> B </s>), because
    transformers 5 no longer exposes build_inputs_with_special_tokens.
    """
    a = tokenizer("first", add_special_tokens=False)["input_ids"]
    b = tokenizer("second", add_special_tokens=False)["input_ids"]
    pair = tokenizer("first", "second")["input_ids"]
    i = next(k for k in range(len(pair)) if pair[k:k + len(a)] == a)
    j = next(k for k in range(i + len(a), len(pair)) if pair[k:k + len(b)] == b)
    return pair[:i], pair[i + len(a):j], pair[j + len(b):]


def _head_tail_ids(tokenizer, first: str, article: str, template: tuple) -> list[int]:
    """Pair input where a long article keeps its start and its last TAIL_TOKENS.

    The claim is never cut. The tail is at most half of the space left, so a
    short budget still keeps some of the start. Articles that fit are encoded
    exactly as with truncation.
    """
    pre, mid, post = template
    ids_a = tokenizer(first, add_special_tokens=False)["input_ids"]
    ids_b = tokenizer(article, add_special_tokens=False)["input_ids"]
    budget = max(0, MAX_SOURCE_TOKENS - len(ids_a) - len(pre) - len(mid) - len(post))
    if len(ids_b) > budget:
        tail = min(TAIL_TOKENS, budget // 2)
        ids_b = ids_b[:budget - tail] + (ids_b[-tail:] if tail else [])
    return pre + ids_a + mid + ids_b + post


def _encode(tokenizer, df: pd.DataFrame, with_targets: bool, input_mode: str = "truncate",
            labels: list[str] | None = None) -> list[dict]:
    firsts = _first_segments(df, labels)
    if input_mode == "headtail":
        template = _pair_template(tokenizer)
        all_ids = [_head_tail_ids(tokenizer, a, b, template)
                   for a, b in zip(firsts, df["main_text"])]
        rows = [{"input_ids": ids, "attention_mask": [1] * len(ids)} for ids in all_ids]
    else:
        enc = tokenizer(firsts, df["main_text"].tolist(), truncation="only_second",
                        max_length=MAX_SOURCE_TOKENS)
        rows = [{"input_ids": ids, "attention_mask": mask}
                for ids, mask in zip(enc["input_ids"], enc["attention_mask"])]
    if with_targets:
        targets = tokenizer(text_target=df["explanation"].tolist(), truncation=True,
                            max_length=MAX_TARGET_TOKENS)["input_ids"]
        for row, target in zip(rows, targets):
            row["labels"] = target
    return rows


def train(epochs: int = 5, lr: float = 3e-5, batch_size: int = 4, grad_accum: int = 4,
          eval_max_length: int = 128, input_mode: str = "truncate",
          label_conditioned: bool = False, min_target_words: int = 0) -> Path:
    """Fine-tune on train, evaluate ROUGE-L on validation after each epoch, keep the best."""
    from transformers import (AutoModelForSeq2SeqLM, AutoTokenizer, DataCollatorForSeq2Seq,
                              Seq2SeqTrainer, Seq2SeqTrainingArguments, set_seed)

    name = model_name(input_mode, label_conditioned, min_target_words)
    out_dir = model_dir(name)
    set_seed(SEED)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
    model.generation_config.no_repeat_ngram_size = NO_REPEAT_NGRAM

    train_df = load_clean("train")
    train_df = train_df[train_df["has_explanation"]]
    if min_target_words:
        before = len(train_df)
        train_df = train_df[train_df["explanation"].str.split().str.len() >= min_target_words]
        print(f"min_target_words={min_target_words}: {before - len(train_df)} of {before} "
              "train examples dropped")
    val_df = load_clean("validation")
    val_df = val_df[val_df["has_explanation"]]
    references = val_df["explanation"].tolist()

    def gold(df: pd.DataFrame) -> list[str] | None:
        return df["label_name"].tolist() if label_conditioned else None

    def compute_metrics(eval_pred) -> dict:
        ids = eval_pred.predictions
        ids[ids < 0] = tokenizer.pad_token_id
        preds = tokenizer.batch_decode(ids, skip_special_tokens=True)
        return {name: float(s.mean()) for name, s in rouge_per_example(references, preds).items()}

    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    args = Seq2SeqTrainingArguments(
        output_dir=str(out_dir / "checkpoints"),
        num_train_epochs=epochs,
        learning_rate=lr,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=8,
        gradient_accumulation_steps=grad_accum,
        weight_decay=0.01,
        warmup_steps=0.06,  # a float < 1 is a ratio of the training steps (transformers 5)
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="rougeL",
        predict_with_generate=True,
        generation_max_length=eval_max_length,
        generation_num_beams=NUM_BEAMS,
        bf16=bf16,
        fp16=torch.cuda.is_available() and not bf16,
        logging_steps=50,
        report_to="none",
        seed=SEED,
    )
    trainer = Seq2SeqTrainer(
        model=model,
        args=args,
        data_collator=DataCollatorForSeq2Seq(tokenizer, model=model),
        train_dataset=_encode(tokenizer, train_df, True, input_mode, gold(train_df)),
        eval_dataset=_encode(tokenizer, val_df, True, input_mode, gold(val_df)),
        processing_class=tokenizer,
        compute_metrics=compute_metrics,
    )
    trainer.train()

    best = out_dir / "best"
    trainer.save_model(str(best))
    tokenizer.save_pretrained(str(best))
    variant = {"input_mode": input_mode, "label_conditioned": label_conditioned,
               "min_target_words": min_target_words}
    (best / VARIANT_FILE).write_text(json.dumps(variant, indent=2) + "\n", encoding="utf-8")
    pd.DataFrame(trainer.state.log_history).to_csv(out_dir / "log_history.csv", index=False)
    print(f"Best checkpoint: {trainer.state.best_model_checkpoint} -> {best}")
    return best


def load_variant(name: str) -> dict:
    """Settings a model was trained with; the original model has no file and the defaults."""
    path = model_dir(name) / "best" / VARIANT_FILE
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    if name != "bart":
        raise FileNotFoundError(f"{path} not found: train the model first")
    return {"input_mode": "truncate", "label_conditioned": False, "min_target_words": 0}


def resolve_labels(df: pd.DataFrame, source: str) -> list[str]:
    """Label names for the rows of df: "gold", or a Task 1 CSV with claim_id, pred (0-3)."""
    if source == "gold":
        return df["label_name"].tolist()
    pred = pd.read_csv(source, usecols=["claim_id", "pred"], dtype={"claim_id": str})
    rows = df[["claim_id"]].merge(pred, on="claim_id", how="left", validate="one_to_one")
    if rows["pred"].isna().any():
        raise ValueError(f"{source}: {rows['pred'].isna().sum()} claims without a predicted label")
    return rows["pred"].astype(int).map(LABELS).tolist()


@torch.no_grad()
def generate(df: pd.DataFrame, max_length: int, length_penalty: float,
             model_path: Path = MODELS / "bart-base" / "best", batch_size: int = 16,
             input_mode: str = "truncate", labels: list[str] | None = None) -> list[str]:
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    device = _device()
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_path).to(device).eval()
    rows = _encode(tokenizer, df, False, input_mode, labels)

    preds = []
    for start in tqdm(range(0, len(rows), batch_size), desc=f"len{max_length} lp{length_penalty}"):
        batch = tokenizer.pad(rows[start:start + batch_size], return_tensors="pt").to(device)
        with torch.autocast(device_type=device, enabled=device == "cuda"):
            out = model.generate(**batch, num_beams=NUM_BEAMS, max_length=max_length,
                                 length_penalty=length_penalty,
                                 no_repeat_ngram_size=NO_REPEAT_NGRAM, early_stopping=True)
        preds.extend(s.strip() for s in tokenizer.batch_decode(out, skip_special_tokens=True))
    return preds


def _fmt(x: float) -> str:
    return f"{x:g}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p_train = sub.add_parser("train")
    p_train.add_argument("--epochs", type=int, default=5)
    p_train.add_argument("--lr", type=float, default=3e-5)
    p_train.add_argument("--input", choices=INPUT_MODES, default="truncate")
    p_train.add_argument("--label-conditioned", action="store_true")
    p_train.add_argument("--min-target-words", type=int, default=0)
    p_pred = sub.add_parser("predict")
    p_pred.add_argument("--model", default="bart", help="model name, e.g. bart_headtail")
    p_pred.add_argument("--labels", default=None,
                        help='for a label-conditioned model: "gold" or a Task 1 predictions CSV')
    p_pred.add_argument("--split", choices=["validation", "test"], default="validation")
    p_pred.add_argument("--max-length", type=int, nargs="+", default=[128, 256])
    p_pred.add_argument("--length-penalty", type=float, nargs="+", default=[1.0, 2.0])
    args = parser.parse_args()

    if args.command == "train":
        train(epochs=args.epochs, lr=args.lr, input_mode=args.input,
              label_conditioned=args.label_conditioned, min_target_words=args.min_target_words)
        return

    if args.split == "test" and (len(args.max_length) != 1 or len(args.length_penalty) != 1):
        parser.error("on test pass exactly one --max-length and one --length-penalty, "
                     "chosen on validation")
    variant = load_variant(args.model)
    if variant["label_conditioned"] != (args.labels is not None):
        parser.error(f"{args.model}: pass --labels if and only if the model is label-conditioned")

    df = load_clean(args.split)
    labels = resolve_labels(df, args.labels) if args.labels else None
    name = args.model
    if args.labels:
        name += "_oracle" if args.labels == "gold" else "_pred"
    out_dir = RESULTS if args.split == "test" else RESULTS / args.split
    out_dir.mkdir(parents=True, exist_ok=True)
    for max_length in args.max_length:
        for length_penalty in args.length_penalty:
            preds = generate(df, max_length, length_penalty, model_dir(args.model) / "best",
                             input_mode=variant["input_mode"], labels=labels)
            file_name = (name if args.split == "test"
                         else f"{name}_len{max_length}_lp{_fmt(length_penalty)}")
            path = out_dir / f"{file_name}.csv"
            pd.DataFrame({"claim_id": df["claim_id"], "pred": preds}).to_csv(path, index=False)
            print(f"Saved {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
