"""Caricamento, pulizia e selezione dell'evidenza (persona A).

Qui va portata la pulizia del notebook
`notebooks/PUBHEALTH_esplorazione_e_pulizia.ipynb`, così tutti la importano
invece di rieseguire il notebook:

- load_raw()          scarica i parquet da Hugging Face
- clean(splits)       label -1, claim/articolo vuoti, duplicati, sovrapposizioni train vs val/test
- select_evidence()   le 5 frasi dell'articolo più simili al claim (sentence embeddings)
- mask_verdicts()     maschera le frasi da verdetto ("we rate", "mostly false", ...) per l'analisi 1
- load_clean(split)   legge data/processed/{split}.parquet

Chiave comune tra tutti i file: la colonna `claim_id`.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"

HF_BASE = (
    "https://huggingface.co/datasets/ImperialCollegeLondon/health_fact/"
    "resolve/refs%2Fconvert%2Fparquet/default"
)
SPLITS = ["train", "validation", "test"]
LABELS = {0: "false", 1: "mixture", 2: "true", 3: "unproven"}
