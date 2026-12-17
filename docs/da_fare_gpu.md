# Da fare sul PC con GPU (esperimenti BART)

Promemoria operativo. Il perché di ogni esperimento è in [esperimenti_bart.md](esperimenti_bart.md).

Già verificato senza GPU, il 17/12/2026:

- il codice nuovo di `src/summarization/bart.py` fa train e predict dall'inizio alla fine (mini-addestramento su CPU con 24 esempi);
- le predizioni di PubMedBERT si caricano con `--labels`: 1.233 claim sul test e 1.214 sul validation, tutte le etichette valide, macro-F1 uguale a quella dei colleghi (0,590 sul test, 0,618 sul validation);
- gli input condizionati sono sempre `verdict: <etichetta> | <claim>`, sia con il troncamento sia con testa+coda.

## 0. Preparazione

```bash
git checkout text-summarization && git pull
python -m venv .venv && .venv\Scripts\activate      # se il venv non c'è già
pip install -r requirements.txt                      # con torch per CUDA, vedi README
python src/data.py                                   # se data/processed/ non c'è
python -c "import torch; print(torch.cuda.is_available())"   # deve stampare True
```

Servono le predizioni di PubMedBERT sul test, che stanno nel branch `classification`. Se quel branch non è ancora stato unito, copiale in locale **senza fare commit** del file:

```bash
git show origin/classification:results/classification/pubmedbert__claim_evidence.csv \
    > results/classification/pubmedbert__claim_evidence.csv
```

## 1. Testa + coda (il più semplice, farlo per primo)

```bash
python -m src.summarization.bart train --input headtail
python -m src.summarization.bart predict --model bart_headtail --split validation
python -m src.metrics results/summarization/validation/bart_headtail_*.csv \
    --task summarization --split validation --format csv \
    --output results/summarization/validation_metrics_bart_headtail.csv
```

Dal file di metriche scegli la combinazione con il ROUGE-L più alto (`len128`/`len256`, `lp1`/`lp2`). Poi esegui una sola volta sul test:

```bash
python -m src.summarization.bart predict --model bart_headtail --split test \
    --max-length <L> --length-penalty <P>
```

## 2. Condizionato sul verdetto (analisi 3, il più importante per il report)

```bash
python -m src.summarization.bart train --label-conditioned
python -m src.summarization.bart predict --model bart_label --labels gold --split validation
python -m src.metrics results/summarization/validation/bart_label_oracle_*.csv \
    --task summarization --split validation --format csv \
    --output results/summarization/validation_metrics_bart_label.csv
# con <L>, <P> scelti sopra, una volta sola sul test:
python -m src.summarization.bart predict --model bart_label --labels gold --split test \
    --max-length <L> --length-penalty <P>          # -> bart_label_oracle.csv (tetto)
python -m src.summarization.bart predict --model bart_label --split test \
    --labels results/classification/pubmedbert__claim_evidence.csv \
    --max-length <L> --length-penalty <P>          # -> bart_label_pred.csv (sistema vero)
```

**Controllo obbligatorio:** il modello non deve ricopiare il prefisso `verdict: ...` nella spiegazione. Nel mini-test su CPU l'ha fatto, ma quel modello aveva fatto un solo passo di addestramento. Se lo fa, l'analisi 2 ritrova il verdetto per il motivo sbagliato:

```bash
python -c "import pandas as pd; p=pd.read_csv('results/summarization/bart_label_pred.csv')['pred']; print(p.str.contains('verdict', case=False).mean())"
```

Deve essere circa 0. Se non lo è, fermati e guardiamo insieme prima di usare i numeri.

## 3. Target puliti (solo se resta tempo)

```bash
python -m src.summarization.bart train --min-target-words 15
python -m src.summarization.bart predict --model bart_min15 --split validation
```

Poi le stesse metriche, la stessa scelta e lo stesso predict sul test dell'esperimento 1.

## 4. Confronto sul test, per ogni nuovo file `<nome>.csv`

```bash
python -m src.metrics results/summarization/bart.csv results/summarization/<nome>.csv \
    --task summarization --split test --format csv --compare \
    --output results/summarization/test_bootstrap_<nome>.csv
python -m src.summarization.qualitative --predictions results/summarization/<nome>.csv
```

Alla fine, un solo giro dell'analisi 2 con tutti i sistemi (i file vengono riscritti):

```bash
python -m src.analysis.explanation_verdict \
    --systems claim lead3 textrank2 textrank_claim2 bart bart_headtail bart_label_oracle bart_label_pred
```

## Numeri di riferimento (test, ROUGE-L)

| Sistema | ROUGE-L |
|---|--:|
| claim ripetuto | 0,207 |
| TextRank guidato dal claim, 2 frasi | 0,176 |
| BART attuale (len256, lp1) | 0,281 |
| tetto estrattivo, 1 frase (legge la gold) | 0,277 |
| tetto estrattivo, 2 frasi (legge la gold) | 0,323 |

Il tetto estrattivo prende dall'articolo la frase (o le due frasi) più simili alla spiegazione del giornalista. Non è un sistema, perché legge la risposta. Dice solo quanto ROUGE-L si ottiene al massimo copiando dall'articolo. Sul validation vale 0,272 con una frase e 0,320 con due. Calcolato il 17/12/2026 con uno script provvisorio, non ancora nel repository.

BART attuale supera già la migliore frase singola e sta a 0,04 dalla migliore coppia di frasi. Quindi il ROUGE-L basso dipende soprattutto dal compito: i giornalisti scrivono con parole proprie, e copiando dall'articolo non si va molto oltre. Da varianti di BART aspettati guadagni di pochi centesimi. Il problema più serio resta la coerenza col verdetto sui claim falsi.

Un guadagno di 0,01 di ROUGE-L su BART va confermato dal bootstrap. Per l'esperimento 2 conta di più la coerenza col verdetto (F1 di `false` nell'analisi 2, oggi 0,36) che il ROUGE.

## Cosa salvare nel commit dopo

- sì: `results/summarization/*.csv`, `results/summarization/validation/*.csv`, i file di metriche e bootstrap, `results/analysis/` dell'analisi 2;
- no: `models/` (già ignorato) e `results/classification/pubmedbert__claim_evidence.csv` se l'hai copiato a mano.

Poi aggiorna i numeri in `docs/esperimenti_bart.md` e nel README.
