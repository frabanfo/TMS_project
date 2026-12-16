# Analisi 2: il verdetto si ricostruisce dalla spiegazione?

Un classificatore impara a leggere il verdetto dalle spiegazioni dei giornalisti e viene poi applicato alle spiegazioni generate. Se ritrova il verdetto giusto, la spiegazione è coerente con l'etichetta.

```bash
python -m src.analysis.explanation_verdict
python -m src.metrics results/analysis/explanation_verdict/*.csv --split test \
    --format csv --output results/analysis/explanation_verdict_test_metrics.csv
```

## Metodo

- **Classificatore:** TF-IDF (parole e coppie di parole, stessa configurazione del Task 1) + Logistic Regression con `class_weight="balanced"`. Si addestra sulle spiegazioni gold del train (9.796). C si sceglie sulle spiegazioni gold del validation con la macro-F1: C = 0,3, macro-F1 val = 0,559.
- **Applicazione:** lo stesso modello, senza riaddestrarlo, legge le spiegazioni del test di ogni sistema:
  - `gold`: le spiegazioni dei giornalisti, cioè il tetto;
  - `claim`: il claim al posto della spiegazione, cioè quanto verdetto si ricava senza spiegare nulla;
  - `lead3`, `textrank2`, `textrank_claim2`, `bart`: i sistemi del Task 2.
- **Metriche:** quelle del Task 1 (`src/metrics.py`). Le differenze tra BART e gli altri sistemi si verificano con un bootstrap appaiato (1.000 ricampionamenti, intervallo al 95%).

## Risultati (test, 1.233 claim)

| Sistema | ROUGE-L | macro-F1 | accuracy | F1 false | F1 mixture | F1 true | F1 unproven |
|---|--:|--:|--:|--:|--:|--:|--:|
| gold (tetto) | – | **0,516** | 0,620 | 0,539 | 0,502 | 0,753 | 0,268 |
| claim | 20,7 | 0,289 | 0,512 | 0,356 | 0,019 | 0,666 | 0,113 |
| lead3 | 14,4 | 0,445 | 0,592 | 0,568 | 0,344 | 0,709 | 0,159 |
| textrank2 | 16,7 | 0,463 | 0,614 | **0,585** | 0,309 | 0,749 | 0,211 |
| textrank_claim2 | 17,6 | 0,437 | 0,593 | 0,570 | 0,260 | 0,721 | 0,198 |
| bart | **28,1** | 0,426 | 0,544 | **0,362** | 0,392 | 0,744 | 0,205 |

Bootstrap appaiato, BART contro gli altri (differenza = altro − BART):

| Contro | Δ macro-F1 [IC 95%] | Δ F1 false [IC 95%] |
|---|---|---|
| gold | +0,090 [+0,050, +0,129] | +0,177 [+0,121, +0,232] |
| lead3 | +0,019 [−0,024, +0,059] | +0,206 [+0,150, +0,264] |
| textrank2 | +0,038 [−0,000, +0,076] | +0,224 [+0,164, +0,278] |
| textrank_claim2 | +0,011 [−0,025, +0,047] | +0,209 [+0,148, +0,264] |
| claim | −0,137 [−0,174, −0,102] | −0,006 [−0,058, +0,046] |

## Cosa dicono i numeri

1. **ROUGE e verdetto non vanno insieme.** BART ha il ROUGE-L più alto (28,1 contro 14-18 delle estrattive). Sulla macro-F1 del verdetto, però, non è migliore di nessuna baseline estrattiva: le differenze non sono significative, e quella con TextRank è al limite.
2. **Sui claim falsi BART perde il verdetto.** L'F1 di `false` è 0,36 per BART e 0,57-0,59 per le estrattive: circa 21 punti in meno, significativo contro tutte. È lo stesso valore che si ottiene dando al classificatore solo il claim (0,356). Le spiegazioni di BART, quindi, non aggiungono informazione sul fatto che un claim sia falso.
3. **Il motivo è il template "What's true / What's false".** Dei 388 claim `false`, le spiegazioni di BART vengono classificate `mixture` 184 volte, contro 86 per le spiegazioni gold e 35 per TextRank. Tra i 71 claim `false` in cui BART copia il claim nello slot "What's true" (flag `claim_as_true` dell'[analisi qualitativa](analisi_qualitativa.md)), il 96% viene classificato `mixture` e nessuno `false`.
4. **Le estrattive non hanno il template.** Le frasi esplicite di verdetto ("we rate this claim false") sono rarissime in tutti i sistemi: da 2 a 9 su 1.233. Il segnale di `false` che il classificatore ha imparato è diffuso (negazioni come "no", "not", "never", "wrong", poi "claim", "fake news"). Le estrattive lo conservano perché riprendono la lingua dell'articolo. I termini che pesano di più verso `mixture` sono invece quelli del template ("what true", "what false"): compaiono nel 39% delle spiegazioni di BART per i claim falsi, contro il 7% di TextRank. In compenso le estrattive riconoscono peggio le vere `mixture`: F1 0,26-0,34 contro 0,39 di BART.
5. **Il claim da solo dice poco a questo classificatore:** macro-F1 0,289, quasi zero su `mixture`. Il verdetto letto nelle spiegazioni quindi non viene dalla ripetizione del claim. Questo dato non va confrontato con il "solo claim" dell'analisi 1: là il classificatore è addestrato sui claim, qui sulle spiegazioni.

## Limiti

- **Il tetto è basso.** Anche sulle spiegazioni gold la macro-F1 è solo 0,516: molte spiegazioni non dichiarano il verdetto, e circa il 13% non è nemmeno una spiegazione (titoli, citazioni; vedi l'analisi qualitativa). I valori dei sistemi vanno letti rispetto a questo tetto, non rispetto a 1.
- **Il classificatore premia la forma.** "What's true … What's false" viene letto come `mixture` qualunque cosa contenga. Per questo una spiegazione che presenta come vero un claim falso risulta `mixture`, non `true`. L'analisi sottostima quindi la gravità degli errori di BART: nella lettura manuale molti di questi casi sono inversioni del verdetto, non sfumature.
- **Un classificatore lineare su parole** coglie le espressioni del verdetto, non il ragionamento. Una spiegazione che smentisce il claim senza usare le formule abituali può essere classificata male.
- **`unproven` ha 45 esempi nel test:** le sue F1 oscillano molto.

## Collegamento con l'analisi 3

BART condizionato sull'etichetta predetta dovrebbe correggere proprio il punto 2. Le misure da riportare sono l'F1 di `false` di questa analisi e il tasso di `claim_as_true` sui claim `false`, oggi al 18%.
