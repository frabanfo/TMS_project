"""Run all combinations or select e.g. --model pubmedbert --variant claim_only."""
import argparse
import json
import shutil
import subprocess
import sys
import pandas as pd
from src.classification import transformer as t
from src.metrics import evaluate_predictions


def run(*args):
    subprocess.run([sys.executable, "-u", "-m", "src.classification.transformer", *args], check=True)


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=t.MODELS)
    parser.add_argument("--variant", choices=t.VARIANTS)
    parser.add_argument("--fixed-lr", type=float, help="fissa il learning rate, scegli solo l'epoca sul validation")
    parser.add_argument("--resume-lr", type=float, help="riprendi il training interrotto per questo lr")
    options = parser.parse_args()
    if options.resume_lr is not None and not (options.model and options.variant):
        parser.error("--resume-lr richiede --model e --variant")
    val = t.load_clean("validation")
    folder = t.RESULTS / "training_logs"
    folder.mkdir(parents=True, exist_ok=True)
    output = t.RESULTS / "transformers_test.json"
    results = json.loads(output.read_text()) if output.exists() else {}
    for model in ([options.model] if options.model else t.MODELS):
        for variant in ([options.variant] if options.variant else t.BASE_VARIANTS):
            name = f"{model}__{variant}"
            selected = folder / f"{name}__selected.json"
            predictions = t.RESULTS / f"{name}.csv"
            if name in results and predictions.exists() and selected.exists():
                if options.fixed_lr is not None and json.loads(selected.read_text())["lr"] != options.fixed_lr:
                    parser.error(f"{name} ha già un test con un altro learning rate")
                print("Already evaluated", name, flush=True)
                continue
            args = ["--model", model, "--variant", variant]
            root = t.MODELS_DIR / name
            trials = []
            rates = (2e-5, 3e-5)
            if options.fixed_lr is not None:
                if options.fixed_lr not in rates:
                    parser.error(f"--fixed-lr deve essere uno di {rates}")
                rates = (options.fixed_lr,)
            if options.resume_lr is not None and options.resume_lr not in rates:
                parser.error(f"--resume-lr deve essere uno di {rates}")
            for rate in rates:
                lr = f"{rate:g}"
                candidate = root / f"lr{lr}"
                report = folder / f"{name}__lr{lr}.json"
                if not (candidate.exists() and report.exists()):
                    print("Training", name, lr, flush=True)
                    resume = ["--resume"] if rate == options.resume_lr else []
                    run("train", *args, "--lr", lr, "--batch-size", "4", "--grad-accum", "4", *resume)
                    csv = t.RESULTS / "validation" / f"{name}.csv"
                    scores = evaluate_predictions(val, csv)
                    log = pd.read_csv(folder / f"{name}__lr{lr}.csv")
                    epoch = log.loc[log.eval_macro_f1.idxmax(), "epoch"]
                    shutil.copyfile(csv, report.with_suffix(".pred.csv"))
                    save(report, dict(lr=float(lr), epoch=float(epoch), **scores))
                    (root / "best").rename(candidate)
                trials.append((json.loads(report.read_text()), candidate, report))
            winner, candidate, report = max(trials, key=lambda x: x[0]["macro_f1"])
            shutil.copyfile(report.with_suffix(".pred.csv"), t.RESULTS / "validation" / f"{name}.csv")
            shutil.copytree(candidate, root / "best", dirs_exist_ok=True)
            save(selected, winner)
            print("Selected", name, winner, flush=True)
            t.predict(model, variant, "test", batch_size=4)
            results[name] = evaluate_predictions(t.load_clean("test"), predictions)
            save(output, results)
            print("Test", name, results[name], flush=True)


if __name__ == "__main__":
    main()
