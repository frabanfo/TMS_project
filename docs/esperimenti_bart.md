# Esperimenti per migliorare BART (Task 2)

Tre varianti di BART-base, già implementate in `src/summarization/bart.py` ma **non ancora addestrate**. Ognuna si addestra e si sceglie sul validation per conto suo, poi si confronta con il BART attuale.

## Perché

Diagnosi su BART attuale (test, 1.233 claim):

| Misura | Valore |
|---|---|
| ROUGE-L per etichetta | `false` **0,240** · `mixture` 0,275 · `true` 0,307 · `unproven` 0,314 |
| Coerenza col verdetto sui `false` (analisi qualitativa) | 4 su 16 |
| F1 di `false` letta dalle spiegazioni (analisi 2) | 0,36, come il solo claim |
| Articoli più lunghi dell'input di BART (1.024 token) | 34% |
| Claim in cui la frase dell'articolo più vicina alla spiegazione gold cade dopo il taglio | 14% |

Il punto debole sono i claim falsi. In più, a una parte delle spiegazioni manca la frase giusta, perché il fact-checker conclude in fondo all'articolo e BART ne legge solo l'inizio.

Le scelte di progetto qui sotto sono fatte **sul validation**, non sul test.

## Esperimento 1: input testa + coda (`--input headtail`)

Quando l'articolo non entra nei 1.024 token, invece di tagliare la fine si tengono l'inizio e gli ultimi 400 token. Gli articoli che entrano restano identici a prima: verificato token per token su 712 articoli del validation.

Validation, quota di claim in cui la frase più vicina alla spiegazione gold è dentro l'input:

| Input | Quota |
|---|--:|
| troncamento attuale | 84,7% |
| testa + ultimi 200 token | 92,7% |
| testa + ultimi 300 token | 93,5% |
| **testa + ultimi 400 token** | **94,9%** |
| testa + ultimi 500 token | 94,0% |

```bash
python -m src.summarization.bart train --input headtail
python -m src.summarization.bart predict --model bart_headtail --split validation
python -m src.metrics results/summarization/validation/bart_headtail_*.csv \
    --task summarization --split validation --format csv \
    --output results/summarization/validation_metrics_bart_headtail.csv
# scelta di max-length / length-penalty col ROUGE-L, poi una sola volta:
python -m src.summarization.bart predict --model bart_headtail --split test \
    --max-length <L> --length-penalty <P>
```

## Esperimento 2: BART condizionato sul verdetto (`--label-conditioned`, analisi 3)

Prima del claim si scrive il verdetto, `verdict: false | <claim>`. In training e nella scelta dell'epoca si usa l'etichetta gold. In predizione ci sono due modi:

- `--labels gold` (**oracolo**): quanto migliora la spiegazione se il verdetto è noto. È un tetto, non un sistema confrontabile con gli altri.
- `--labels <csv>`: etichette predette dal Task 1, ad esempio `results/classification/tfidf_lr__claim_evidence.csv`. Il formato (`claim_id, pred` con l'etichetta numerica) è già quello del Task 1.

```bash
python -m src.summarization.bart train --label-conditioned
python -m src.summarization.bart predict --model bart_label --labels gold --split validation
python -m src.metrics results/summarization/validation/bart_label_oracle_*.csv \
    --task summarization --split validation --format csv \
    --output results/summarization/validation_metrics_bart_label.csv
python -m src.summarization.bart predict --model bart_label --labels gold --split test \
    --max-length <L> --length-penalty <P>                    # -> bart_label_oracle.csv
# quando il Task 1 ha le predizioni sul test:
python -m src.summarization.bart predict --model bart_label --split test \
    --labels results/classification/<modello>__<variante>.csv \
    --max-length <L> --length-penalty <P>                    # -> bart_label_pred.csv
```

Misure da riportare, oltre al ROUGE-L: F1 di `false` dell'analisi 2 e tasso di `claim_as_true` sui `false` (oggi 18%).

## Esperimento 3: target di training più puliti (`--min-target-words 15`)

Si tolgono dal train le spiegazioni gold sotto le 15 parole: titoli e citazioni, circa il 10% sul validation. Validation e test restano intatti, così i numeri restano confrontabili. Effetto atteso minore degli altri due.

```bash
python -m src.summarization.bart train --min-target-words 15
python -m src.summarization.bart predict --model bart_min15 --split validation
```

Le opzioni si possono combinare (ad esempio `--input headtail --label-conditioned` dà `bart_headtail_label`). Per il report conviene però prima misurarle una alla volta.

## Confronto sul test

Per ogni nuova variante `<nome>`, dopo l'unica predizione sul test:

```bash
# ROUGE / BERTScore e bootstrap appaiato contro il BART attuale
python -m src.metrics results/summarization/bart.csv results/summarization/<nome>.csv \
    --task summarization --split test --format csv --compare \
    --output results/summarization/test_bootstrap_<nome>.csv
# analisi 2: elencare tutti i sistemi, perché i file di accordo e bootstrap vengono riscritti
python -m src.analysis.explanation_verdict --systems claim lead3 textrank2 textrank_claim2 bart <nome>
# flag automatici dell'analisi qualitativa
python -m src.summarization.qualitative --predictions results/summarization/<nome>.csv
```

## Ordine consigliato

1. **testa + coda**: la modifica più piccola, e migliora l'input di un claim su tre;
2. **condizionato sul verdetto**, con oracolo: risponde alla domanda dell'analisi 3 ed è il più importante per il report;
3. **target puliti**, se resta tempo.

Ogni esperimento è un addestramento di BART-base, con le stesse risorse del modello attuale. I modelli vanno in `models/<nome>/best` (non versionato), insieme a `bart_variant.json` con le impostazioni usate.
