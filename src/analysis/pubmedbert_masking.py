"""Sensibilità su validation, usando solo il checkpoint con evidenza intera.

Eseguire con python -m src.analysis.pubmedbert_masking.
"""
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding

from src.analysis.masking import audit, random_drop
from src.classification import transformer as t
from src.data import MASK_MODES, ROOT, load_clean
from src.metrics import classification_metrics


@torch.inference_mode()
def predict_unique(frame, batch_size=4):
    path = t.MODELS_DIR / "pubmedbert__claim_evidence" / "best"
    tokenizer = AutoTokenizer.from_pretrained(path)
    device = t._device()
    net = AutoModelForSequenceClassification.from_pretrained(path).to(device).eval()
    collate = DataCollatorWithPadding(tokenizer, pad_to_multiple_of=16)
    rows = t._encode(tokenizer, frame, "evidence", with_labels=False)
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["input_ids"]))
    pred = np.empty(len(rows), dtype=int)
    for start in tqdm(range(0, len(rows), batch_size), desc="PubMedBERT validation"):
        indices = order[start:start + batch_size]
        batch = collate([rows[i] for i in indices]).to(device)
        pred[indices] = net(**batch).logits.argmax(dim=-1).cpu().numpy()
    return pred


def main():
    val = load_clean("validation")
    groups, versions, _, _ = audit(val, "validation")
    inputs = {"unmasked": val.evidence.tolist()}
    inputs.update({mode: versions[mode] for mode in MASK_MODES})
    for seed in range(10):
        inputs[f"random_{seed}"] = random_drop(groups, versions["drop_counts"], seed)

    # La stessa coppia claim-evidenza ha la stessa predizione in tutti i controlli.
    pairs = {}
    indices = {}
    for mode, texts in inputs.items():
        indices[mode] = [pairs.setdefault((c, e), len(pairs)) for c, e in zip(val.claim, texts, strict=True)]
    unique = pd.DataFrame(list(pairs), columns=["claim", "evidence"])
    labels = predict_unique(unique)
    pred = pd.DataFrame({mode: labels[idx] for mode, idx in indices.items()})
    previous = pd.read_csv(t.RESULTS / "validation" / "pubmedbert__claim_evidence.csv",
                           dtype={"claim_id": str}).set_index("claim_id")
    if not np.array_equal(pred.unmasked, previous.loc[val.claim_id, "pred"]):
        raise ValueError("Il checkpoint non riproduce le predizioni di validation già salvate")

    rows = []
    gold = val.label.to_numpy()
    for mode, values in pred.items():
        metrics = classification_metrics(gold, values)
        changed = values != pred.unmasked
        rows.append(dict(mode=mode, changed_predictions=changed.sum(),
                         gained=(changed & (values == gold)).sum(),
                         lost=(changed & (pred.unmasked == gold)).sum(),
                         macro_f1=metrics["macro_f1"], accuracy=metrics["accuracy"],
                         **{f"f1_{c}": v for c, v in metrics["f1_per_class"].items()}))
    table = pd.DataFrame(rows)
    out = ROOT / "results" / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "pubmedbert_masking_sensitivity.csv", index=False)
    pred.insert(0, "claim_id", val.claim_id.to_numpy())
    pred.to_csv(out / "pubmedbert_masking_validation.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
