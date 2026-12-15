"""BART-base fine-tuned to generate the explanation from claim + article (Task 2).

The input is the pair (claim, main_text): the claim always fits, the article is
truncated to fill MAX_SOURCE_TOKENS. Targets are truncated to MAX_TARGET_TOKENS.

    python -m src.summarization.bart train                      # best epoch by val ROUGE-L
    python -m src.summarization.bart predict --split validation # grid of generation settings
    python -m src.summarization.bart predict --split test --max-length 128 --length-penalty 1.0

The checkpoint with the best validation ROUGE-L is kept in models/bart-base/best
(not versioned). Generation settings are chosen on validation; on test only one
setting is allowed, run once at the end.

Predictions are written as CSV with columns claim_id, pred:
    test        results/summarization/bart.csv
    validation  results/summarization/validation/bart_len<L>_lp<P>.csv
"""

import argparse
from pathlib import Path

import pandas as pd
import torch
from tqdm import tqdm

from src.data import ROOT, load_clean
from src.summarization.metrics import rouge_per_example

RESULTS = ROOT / "results" / "summarization"
MODEL_NAME = "facebook/bart-base"
MODEL_DIR = ROOT / "models" / "bart-base"
MAX_SOURCE_TOKENS = 1024
MAX_TARGET_TOKENS = 256
NUM_BEAMS = 4
NO_REPEAT_NGRAM = 3
SEED = 42


def _device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def _encode(tokenizer, df: pd.DataFrame, with_targets: bool) -> list[dict]:
    enc = tokenizer(df["claim"].tolist(), df["main_text"].tolist(), truncation="only_second",
                    max_length=MAX_SOURCE_TOKENS)
    rows = [{"input_ids": ids, "attention_mask": mask}
            for ids, mask in zip(enc["input_ids"], enc["attention_mask"])]
    if with_targets:
        labels = tokenizer(text_target=df["explanation"].tolist(), truncation=True,
                           max_length=MAX_TARGET_TOKENS)["input_ids"]
        for row, label in zip(rows, labels):
            row["labels"] = label
    return rows


def train(epochs: int = 5, lr: float = 3e-5, batch_size: int = 4, grad_accum: int = 4,
          eval_max_length: int = 128) -> Path:
    """Fine-tune on train, evaluate ROUGE-L on validation after each epoch, keep the best."""
    from transformers import (AutoModelForSeq2SeqLM, AutoTokenizer, DataCollatorForSeq2Seq,
                              Seq2SeqTrainer, Seq2SeqTrainingArguments, set_seed)

    set_seed(SEED)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
    model.generation_config.no_repeat_ngram_size = NO_REPEAT_NGRAM

    train_df = load_clean("train")
    train_df = train_df[train_df["has_explanation"]]
    val_df = load_clean("validation")
    val_df = val_df[val_df["has_explanation"]]
    references = val_df["explanation"].tolist()

    def compute_metrics(eval_pred) -> dict:
        ids = eval_pred.predictions
        ids[ids < 0] = tokenizer.pad_token_id
        preds = tokenizer.batch_decode(ids, skip_special_tokens=True)
        return {name: float(s.mean()) for name, s in rouge_per_example(references, preds).items()}

    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    args = Seq2SeqTrainingArguments(
        output_dir=str(MODEL_DIR / "checkpoints"),
        num_train_epochs=epochs,
        learning_rate=lr,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=8,
        gradient_accumulation_steps=grad_accum,
        weight_decay=0.01,
        warmup_steps=0.06,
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
        train_dataset=_encode(tokenizer, train_df, with_targets=True),
        eval_dataset=_encode(tokenizer, val_df, with_targets=True),
        processing_class=tokenizer,
        compute_metrics=compute_metrics,
    )
    trainer.train()

    best = MODEL_DIR / "best"
    trainer.save_model(str(best))
    tokenizer.save_pretrained(str(best))
    pd.DataFrame(trainer.state.log_history).to_csv(MODEL_DIR / "log_history.csv", index=False)
    print(f"Best checkpoint: {trainer.state.best_model_checkpoint} -> {best}")
    return best


@torch.no_grad()
def generate(df: pd.DataFrame, max_length: int, length_penalty: float,
             model_dir: Path = MODEL_DIR / "best", batch_size: int = 16) -> list[str]:
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    device = _device()
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_dir).to(device).eval()
    rows = _encode(tokenizer, df, with_targets=False)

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
    p_pred = sub.add_parser("predict")
    p_pred.add_argument("--split", choices=["validation", "test"], default="validation")
    p_pred.add_argument("--max-length", type=int, nargs="+", default=[128, 256])
    p_pred.add_argument("--length-penalty", type=float, nargs="+", default=[1.0, 2.0])
    args = parser.parse_args()

    if args.command == "train":
        train(epochs=args.epochs, lr=args.lr)
        return

    if args.split == "test" and (len(args.max_length) != 1 or len(args.length_penalty) != 1):
        parser.error("on test pass exactly one --max-length and one --length-penalty, "
                     "chosen on validation")
    df = load_clean(args.split)
    out_dir = RESULTS if args.split == "test" else RESULTS / args.split
    out_dir.mkdir(parents=True, exist_ok=True)
    for max_length in args.max_length:
        for length_penalty in args.length_penalty:
            preds = generate(df, max_length, length_penalty)
            name = ("bart" if args.split == "test"
                    else f"bart_len{max_length}_lp{_fmt(length_penalty)}")
            path = out_dir / f"{name}.csv"
            pd.DataFrame({"claim_id": df["claim_id"], "pred": preds}).to_csv(path, index=False)
            print(f"Saved {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
