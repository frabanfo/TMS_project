# PUBHEALTH: verifica e spiegazione di affermazioni sulla salute

Progetto di gruppo per il corso di **Text Mining and Search**.

Dato un claim sulla salute pubblica e l'articolo di fact-checking che lo verifica, il sistema:

1. **predice il verdetto** tra quattro classi (`true`, `false`, `mixture`, `unproven`): **Text Classification**;
2. **genera una breve spiegazione** del verdetto, da confrontare con quella scritta dal giornalista: **Text Summarization**.

I due task usano lo stesso dataset e hanno risultati pubblicati con cui confrontarsi.

## Obiettivo

Il paper originale misura già la coerenza delle spiegazioni, quindi non è questo il nostro contributo. Vogliamo capire due cose:

- se i modelli **verificano davvero** il claim o sfruttano **scorciatoie** presenti nei dati;
- se dalla spiegazione generata si riesce a **ricostruire il verdetto**.

## Installazione

Serve Python 3.10 o successivo.

```bash
python -m venv .venv
# Windows:      .venv\Scripts\activate
# Mac / Linux:  source .venv/bin/activate
```

Installare **prima PyTorch**, scegliendo il comando giusto per la propria macchina da [pytorch.org](https://pytorch.org/get-started/locally/):

- **Windows con GPU NVIDIA:** selezionare la versione CUDA. Il comando contiene `--index-url https://download.pytorch.org/whl/cu...`.
- **Mac (Apple Silicon):** basta `pip install torch`, che usa già MPS.

Poi installare il resto:

```bash
pip install -r requirements.txt
```

Su Colab PyTorch è già installato: basta `pip install -r requirements.txt`.

## Dataset

**PUBHEALTH** ([Kotonya e Toni, EMNLP 2020](https://aclanthology.org/2020.emnlp-main.623/)), disponibile su Hugging Face come [`ImperialCollegeLondon/health_fact`](https://huggingface.co/datasets/ImperialCollegeLondon/health_fact). Ogni esempio contiene un claim, il verdetto, l'articolo di fact-checking e la spiegazione del giornalista.

| Split      | Righe | true  | false | mixture | unproven |
|------------|------:|------:|------:|--------:|---------:|
| train      | 9.832 | 51,6% | 30,5% | 14,6%   | 3,0%     |
| validation | 1.225 | 51,3% | 31,0% | 13,4%   | 3,3%     |
| test       | 1.235 | 48,5% | 31,4% | 16,3%   | 3,6%     |

Le classi sono molto sbilanciate: `unproven` è solo il 3% circa.

Il loader a script di Hugging Face non funziona più. La versione parquet invece si carica così:

```python
import pandas as pd

base = "https://huggingface.co/datasets/ImperialCollegeLondon/health_fact/resolve/refs%2Fconvert%2Fparquet/default"
splits = {s: pd.read_parquet(f"{base}/{s}/0000.parquet") for s in ["train", "validation", "test"]}
# etichette: 0 = false, 1 = mixture, 2 = true, 3 = unproven
```

Pulizia (in `src/data.py`), applicata a tutti gli split:

- rimuovere le righe con etichetta `-1` e quelle senza claim o senza articolo;
- rimuovere i claim ripetuti dentro lo stesso split (si tiene la prima occorrenza);
- rimuovere **dal train** i claim che compaiono anche in validation o test. Si tolgono dal train e non dal test, così il test resta quello dei paper e i risultati restano confrontabili.

Le righe senza spiegazione restano: per la summarization si filtrano con la colonna `has_explanation`.

Per generare i dati puliti (scarica il dataset, lo pulisce e seleziona l'evidenza):

```bash
python src/data.py
```

Poi, da codice:

```python
from src.data import load_clean
train = load_clean("train")  # data/processed/train.parquet
```

## Task 1: Text Classification

L'input è il claim più le 5 frasi dell'articolo più simili al claim, scelte con sentence embeddings. Così resta sotto i 512 token: il 72% degli articoli li supera.

Modelli:

- TF-IDF + Logistic Regression / LinearSVC (`class_weight=balanced`)
- sentence embeddings + Logistic Regression
- transformer biomedico fine-tuned (PubMedBERT o BioBERT)
- LLM aperto zero/few-shot

**Metriche:** macro-F1 (principale), accuracy, F1 per classe con quella di `unproven` riportata a parte, matrice di confusione.

## Task 2: Text Summarization

Si genera la spiegazione del verdetto dall'articolo, con il claim all'inizio dell'input.

Modelli:

- il claim stesso come spiegazione (baseline): misura quanto ROUGE premia la semplice ripetizione del claim
- Lead-3 (baseline)
- TextRank, anche nella variante guidata dal claim
- BART-base fine-tuned (varianti da provare: [docs/esperimenti_bart.md](docs/esperimenti_bart.md))
- LLM aperto zero/few-shot: lo stesso prompt produce sia l'etichetta sia la spiegazione

**Metriche:** ROUGE-L (principale: si usa per scegliere gli iperparametri sul validation), ROUGE-1/2, ROUGE-Lsum e BERTScore. Le differenze tra modelli sul test si verificano con un bootstrap appaiato:

```bash
python -m src.metrics <riferimento>.csv <altro>.csv --task summarization --split test --format csv --compare
```

**Analisi qualitativa:** 50 spiegazioni di BART lette accanto a quelle dei giornalisti, più flag automatici su tutto il test (claim copiato, claim messo in "What's true", formule ripetute):

```bash
python -m src.summarization.qualitative    # results/summarization/qualitative/
```

Risultati in [docs/analisi_qualitativa.md](docs/analisi_qualitativa.md).

Come extra, valutazione umana su un campione.

## Analisi originale

1. **Scorciatoie e leakage.** Ogni classificatore viene addestrato in tre varianti: solo claim, claim + evidenza, e claim + evidenza con le frasi da verdetto mascherate (es. "we rate this…"). I risultati si riportano anche separatamente per i claim verificati da un fact-checker e per quelli presi da notizie di agenzia.
2. **Il verdetto si ricostruisce dalla spiegazione?** Un classificatore addestrato sulle spiegazioni dei giornalisti viene applicato alle spiegazioni generate. Se ritrova il verdetto corretto, la spiegazione è coerente con l'etichetta (`python -m src.analysis.explanation_verdict`; risultati in [docs/analisi_verdetto_spiegazione.md](docs/analisi_verdetto_spiegazione.md)).
3. **Summarization condizionata (extra).** BART riceve anche l'etichetta predetta come input (`--label-conditioned`, vedi [docs/esperimenti_bart.md](docs/esperimenti_bart.md)).

## Scope

Il lavoro è diviso in tre livelli. Si passa al successivo solo quando il precedente ha risultati sul test.

| Livello | Contenuto |
|---------|-----------|
| Base    | Baseline classiche, transformer biomedico, Lead-3, TextRank, BART-base, analisi 1 |
| Secondo | LLM aperto su un campione stratificato del test, analisi 2 |
| Extra   | BERT-base di confronto, analisi 3, valutazione umana, più seed |

**Protocollo:** gli iperparametri si scelgono solo sul validation, e il test si usa una volta sola alla fine.

## Riferimenti

- Kotonya, N. e Toni, F. (2020). *Explainable Automated Fact-Checking for Public Health Claims*. EMNLP 2020.
- Zarharan, M. et al. (2024). *Tell Me Why: Explainable Public Health Fact-Checking with Large Language Models*.

## Struttura del repository

```
├── data/                 # non versionata: raw/ e processed/
├── notebooks/            # esplorazione ed esperimenti
├── src/
│   ├── data.py           # caricamento, pulizia, selezione dell'evidenza
│   ├── metrics.py        # metriche comuni
│   ├── classification/   # Task 1
│   ├── summarization/    # Task 2
│   └── analysis/         # analisi 1-3
├── results/              # predizioni (CSV), versionate
└── docs/                 # piano e materiale del report
```

## Stato

🚧 Progetto in fase iniziale.
