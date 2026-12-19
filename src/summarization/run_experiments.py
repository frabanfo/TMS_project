"""Run the three BART experiments (analysis 3 in the README) in sequence, unattended.

Order: label-conditioned, headtail, min15. For each one: train, validation grid,
pick max-length / length-penalty by validation ROUGE-L of that model, one test
prediction, bootstrap against the current BART, qualitative flags. At the end,
analysis 2 with every system that has test predictions.

Resumable: a trained model, a complete validation grid or an existing test file
is not redone (the test is never predicted twice).

    python -m src.summarization.run_experiments     # from the project root

Progress in models/gpu_run_logs/status.json, one log per step in the same folder.
An interrupted training restarts from scratch.
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path.cwd()
PY = sys.executable
SUMM = ROOT / "results" / "summarization"
LOGS = ROOT / "models" / "gpu_run_logs"
STATUS = LOGS / "status.json"
PUBMEDBERT = ROOT / "results" / "classification" / "pubmedbert__claim_evidence.csv"
PREFIX_MAX_RATE = 0.01
GRID = [(L, P) for L in (128, 256) for P in ("1", "2")]

EXPERIMENTS = [
    {"name": "bart_label", "train": ["--label-conditioned"]},
    {"name": "bart_headtail", "train": ["--input", "headtail"]},
    {"name": "bart_min15", "train": ["--min-target-words", "15"]},
]

status: dict = {}


def save_status(key: str, value) -> None:
    status[key] = value
    STATUS.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")


def run(step: str, args: list[str]) -> None:
    log = LOGS / f"{step}.log"
    print(f"[{time.strftime('%H:%M:%S')}] {step}", flush=True)
    start = time.time()
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}
    with log.open("w", encoding="utf-8") as f:
        code = subprocess.run(
            [PY, *args], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, env=env
        ).returncode
    minutes = round((time.time() - start) / 60, 1)
    save_status(step, {"exit": code, "minutes": minutes})
    if code != 0:
        raise RuntimeError(f"{step} failed (exit {code}), see {log}")


def verdict_prefix_rate(path: Path) -> float:
    return float(
        pd.read_csv(path)["pred"].fillna("").str.contains("verdict", case=False).mean()
    )


def pick_setting(metrics_csv: Path) -> tuple[str, str]:
    m = pd.read_csv(metrics_csv)
    best = m.loc[m["rougeL"].idxmax(), "predictions_file"]
    # <name>_len<L>_lp<P>.csv
    stem = Path(best).stem
    length = stem.rsplit("_len", 1)[1].split("_lp")[0]
    penalty = stem.rsplit("_lp", 1)[1]
    return length, penalty


def experiment(exp: dict) -> list[str]:
    """Run one experiment, return the names of its test prediction files."""
    name = exp["name"]
    label = name.endswith("_label")
    labels_gold = ["--labels", "gold"] if label else []
    val_name = f"{name}_oracle" if label else name

    if not (ROOT / "models" / name / "best" / "bart_variant.json").exists():
        run(f"{name}_train", ["-m", "src.summarization.bart", "train", *exp["train"]])

    val_files = [SUMM / "validation" / f"{val_name}_len{L}_lp{P}.csv" for L, P in GRID]
    if not all(p.exists() for p in val_files):
        run(
            f"{name}_predict_val",
            [
                "-m",
                "src.summarization.bart",
                "predict",
                "--model",
                name,
                *labels_gold,
                "--split",
                "validation",
            ],
        )

    if label:
        rate = max(verdict_prefix_rate(p) for p in val_files)
        save_status(f"{name}_verdict_prefix_rate_val", rate)
        if rate > PREFIX_MAX_RATE:
            save_status(
                f"{name}_STOPPED", "the model copies the verdict prefix: test not run"
            )
            return []

    metrics_csv = SUMM / f"validation_metrics_{name}.csv"
    run(
        f"{name}_metrics_val",
        [
            "-m",
            "src.metrics",
            *map(str, val_files),
            "--task",
            "summarization",
            "--split",
            "validation",
            "--format",
            "csv",
            "--output",
            str(metrics_csv),
        ],
    )
    length, penalty = pick_setting(metrics_csv)
    save_status(
        f"{name}_chosen_setting", {"max_length": length, "length_penalty": penalty}
    )

    setting = ["--max-length", length, "--length-penalty", penalty]
    runs = [(val_name, labels_gold)]
    if label:
        runs.append((f"{name}_pred", ["--labels", str(PUBMEDBERT)]))
    outputs = []
    for out_name, labels in runs:
        test_file = SUMM / f"{out_name}.csv"
        if not test_file.exists():
            run(
                f"{out_name}_predict_test",
                [
                    "-m",
                    "src.summarization.bart",
                    "predict",
                    "--model",
                    name,
                    *labels,
                    "--split",
                    "test",
                    *setting,
                ],
            )
        if label:
            save_status(
                f"{out_name}_verdict_prefix_rate_test", verdict_prefix_rate(test_file)
            )
        run(
            f"{out_name}_bootstrap",
            [
                "-m",
                "src.metrics",
                str(SUMM / "bart.csv"),
                str(test_file),
                "--task",
                "summarization",
                "--split",
                "test",
                "--format",
                "csv",
                "--compare",
                "--output",
                str(SUMM / f"test_bootstrap_{out_name}.csv"),
            ],
        )
        run(
            f"{out_name}_qualitative",
            ["-m", "src.summarization.qualitative", "--predictions", str(test_file)],
        )
        outputs.append(out_name)
    return outputs


def main() -> None:
    LOGS.mkdir(parents=True, exist_ok=True)
    if STATUS.exists():
        status.update(json.loads(STATUS.read_text(encoding="utf-8")))
    if not PUBMEDBERT.exists():
        # local copy from the classification branch, not to be committed
        PUBMEDBERT.parent.mkdir(parents=True, exist_ok=True)
        content = subprocess.run(
            [
                "git",
                "show",
                f"origin/classification:{PUBMEDBERT.relative_to(ROOT).as_posix()}",
            ],
            cwd=ROOT,
            capture_output=True,
            check=True,
        ).stdout
        PUBMEDBERT.write_bytes(content)

    systems = ["claim", "lead3", "textrank2", "textrank_claim2", "bart"]
    for exp in EXPERIMENTS:
        try:
            systems += experiment(exp)
        except RuntimeError as e:
            save_status(f"{exp['name']}_ERROR", str(e))
            print(e, file=sys.stderr, flush=True)

    run("analysis2", ["-m", "src.analysis.explanation_verdict", "--systems", *systems])
    save_status("done", time.strftime("%Y-%m-%d %H:%M"))
    print("done", flush=True)


if __name__ == "__main__":
    main()
