# Analisi qualitativa delle spiegazioni generate (Task 2, BART-base)

Lettura di 50 spiegazioni di BART-base sul test, affiancate a quelle dei giornalisti. Serve a due cose:

- capire **come** sbaglia il modello, cosa che ROUGE-L (28,1 sul test) non dice;
- fare da base a un'eventuale **valutazione umana** sullo stesso campione.

> **Attenzione:** questa è una prima lettura fatta da Claude, non da un annotatore umano. Va rivista dal gruppo prima di finire nel report. Non conta come uno dei tre annotatori della valutazione umana.

## Metodo

```bash
python -m src.summarization.qualitative          # predizioni: results/summarization/bart.csv
```

- **Campione:** 50 claim del test, estratti a caso (seed 42) dentro ogni etichetta: 16 `true`, 16 `false`, 10 `mixture`, 8 `unproven`. Le classi rare sono sovra-campionate: in proporzione `unproven` avrebbe 2 esempi. Per questo le percentuali sul campione si leggono per etichetta, oppure si ripesano sulla distribuzione del test (colonna "stima sul test" sotto).
- **File:** [results/summarization/qualitative/sample_bart.csv](../results/summarization/qualitative/sample_bart.csv). Contiene claim, spiegazione gold e predizione affiancate, i flag automatici e le annotazioni.
- **Categorie annotate a mano:**

| Colonna | Valori | Regola |
|---|---|---|
| `verdict` | `consistent` | chi legge solo la spiegazione ricava il verdetto giusto |
| | `inverted` | ricava il verdetto opposto: claim `false`/`unproven` presentato come vero, o claim `true` presentato come falso |
| | `contradictory` | la spiegazione afferma il claim e poi lo nega (tipicamente "What's true: ⟨claim⟩. What's false: ⟨smentita⟩") |
| | `missing` | non si ricava nessun verdetto: claim ripetuto, titolo, solo contesto |
| `generic` | 0/1 | frasi che andrebbero bene per qualunque claim, senza contenuto specifico |
| `claim_copy` | 0/1 | la spiegazione è soprattutto il claim ripetuto o riformulato e non aggiunge nulla |
| `hallucination` | 0/1 | contiene un fatto assente dall'articolo o in contraddizione con esso (controllato cercando nell'articolo) |
| `noisy_gold` | 0/1 | la spiegazione gold non spiega il verdetto: titolo, citazione della bufala, paragrafo fuori tema |

## Risultati

### Coerenza col verdetto

| Etichetta | n | consistent | inverted | contradictory | missing |
|---|--:|--:|--:|--:|--:|
| true | 16 | 12 | 2 | 0 | 2 |
| false | 16 | **4** | **5** | **1** | 6 |
| mixture | 10 | 8 | 0 | 0 | 2 |
| unproven | 8 | 3 | 0 | **3** | 2 |
| **campione** | 50 | 27 | 7 | 4 | 12 |
| **stima sul test** (ripesata) | | 59% | 16% | 3% | 22% |

Il problema principale è il verdetto, non la forma. Sui claim **falsi** solo 4 spiegazioni su 16 dicono che il claim è falso. Le altre lo ribaltano (6) o non prendono posizione (6). Una spiegazione che non prende posizione, su un claim falso, letta da sola sembra una conferma.

### Altri difetti

| Difetto | Campione (50) | Stima sul test |
|---|--:|--:|
| copia del claim (`claim_copy`) | 16 | 28% |
| allucinazione (`hallucination`) | 14 | 30% |
| gold rumoroso (`noisy_gold`) | 9 | 13% |
| frasi generiche (`generic`) | 2 | 3% |

## Cosa sbaglia il modello

### 1. Il claim nello slot "What's true" (verdetto invertito)

Snopes scrive le spiegazioni dei verdetti misti come "What's true: … What's false: …". BART ha imparato la forma ma non quando usarla. Spesso mette il claim, copiato quasi alla lettera, nello slot "What's true", anche quando il claim è falso:

> **33983** [false] *NASA and NOAA faked climate data in the GISTEMP global temperature record to exaggerate global warming.*
> BART: "What's true: NASA and NOAA faked climate data in the GISTEMP global temperature record to exaggerate global warming."

Quando aggiunge anche la parte "What's false", spesso contraddice la prima metà:

> **34698** [unproven] BART: "What's true: The American Ambassador to Libya was raped and murdered […]. What's false: Ambassador Stevens was not raped or murdered."

Su tutto il test (flag automatico `claim_as_true`) succede nel **18% dei claim false e nel 33% degli unproven**, contro il 4% dei true. Il template compare in 228 predizioni, contro le 60 spiegazioni gold che lo usano. Nel train il template caratterizza soprattutto le `mixture` (16% delle spiegazioni, contro il 4% delle `false`). Il modello lo usa invece per tutte le etichette, e così trasforma i falsi in "mezzi veri".

### 2. Copia del claim o del titolo (verdetto assente)

Molte spiegazioni sono il claim ripetuto, a volte in forma di titolo o di domanda: "Wendy Davis says 25,000 American women become pregnant through rape or incest". In 17405 BART restituisce il titolo del blog verificato ("Obama Quietly Uses Executive Orders For Two Gun Control Laws"): letto da solo, sostiene la bufala.

Il motivo è in parte nei dati: il 10% delle spiegazioni gold del test ha al massimo 12 parole, e spesso è il titolo dell'articolo. Il modello impara a produrre titoli: 45 predizioni finiscono con "?", come 45 spiegazioni gold.

Per le notizie di agenzia (`true`, senza fact-checker) riformulare il titolo non è un errore: anche il gold è l'attacco della notizia.

### 3. Allucinazioni che cambiano il senso

Le più gravi invertono un fatto chiave anche senza il template:

- **20583** [true]: l'articolo (Flip-O-Meter) conclude che McDonnell *non* ha cambiato posizione; BART scrive "Gov. Bob McDonnell reverses position".
- **6854** [true]: il deputato chiede di *fermare* i permessi di trivellazione; BART scrive che chiede di farli continuare.
- **17496** [false]: fonde due periodi e scrive "21 percent decrease in water produced", mentre l'articolo dice che l'uso è *aumentato* del 21%. Così sostiene il claim che doveva smentire.
- **8536** [true]: "Firos Purnomo's daughter, Purwarini, was playing in the backyard". Purwarini è la madre, un medico morto di COVID.

Le altre sono minori ma ricorrenti: "published in JAMA" in due recensioni di HealthNewsReview dove la rivista non è nominata, un giorno della settimana inventato, "eastern" al posto di "northwestern".

### 4. Frasi generiche: meno del previsto

Le formule di HealthNewsReview ("does a good job of describing", "this story reports on") sono molto più frequenti che nel gold: "does a good job" compare in 82 predizioni contro 13 spiegazioni gold ([boilerplate_bart.csv](../results/summarization/qualitative/boilerplate_bart.csv)). Però quasi sempre introducono dettagli specifici presi dall'articolo. Solo 2 spiegazioni su 50 sono davvero generiche. Una è la formula di PolitiFact "partially accurate but leaves out important details", che dà il verdetto giusto senza nessuna ragione.

## Cosa funziona

- **Notizie di agenzia e recensioni:** riformulazioni corrette, spesso vicine al gold.
- **Il verdetto scritto nell'articolo:** quando la spiegazione del giornalista compare quasi alla lettera nell'articolo, BART la copia. Succede con FactCheck.org (Q/A in testa) e Full Fact, ad esempio 42116 (ROUGE-L 1,0) e 41318 (0,98). È anche il motivo per cui ROUGE premia BART: copiare la frase giusta vale molto.

## Il gold non è sempre una spiegazione

Nel 13% stimato dei casi la spiegazione di riferimento non spiega il verdetto. Può essere un titolo ("Oregon Governor Signs Gun Confiscation Bill Into Law"), una citazione della bufala stessa ("I am asking Zambians to forgive me…"), un paragrafo fuori tema o un aneddoto. Su questi esempi ROUGE non misura niente. Va detto nel report insieme ai ROUGE "modesti" già previsti dal piano.

## I flag automatici reggono?

Confronto sul campione tra flag automatici e lettura manuale:

| Flag | Segnalati | Confermati | Casi manuali trovati |
|---|--:|--:|--:|
| `claim_as_true` → verdetto inverted/contradictory | 8 | 7 | 7 su 11 |
| `copies_claim` → `claim_copy` | 6 | 6 | 6 su 16 |
| `boilerplate` → `generic` | 6 | 1 | 1 su 2 |

- `claim_as_true` è preciso: l'unico falso positivo è una `mixture`, dove il template è legittimo. Le percentuali sul test intero sono quindi una **stima per difetto** degli errori di verdetto.
- `copies_claim` è preciso ma conservativo: non vede le copie seguite da una frase in più.
- `boilerplate` **non** misura la genericità. Va usato solo come conteggio delle formule ripetute.

## Conseguenze

1. **Analisi 2** (classificatore sulle spiegazioni): ci si aspetta che le spiegazioni generate per i claim `false` vengano spesso classificate come `mixture` o `true`, per via del template. È un'ipotesi da verificare, e questi esempi servono a interpretare la matrice di confusione.
2. **Analisi 3** (BART condizionato sull'etichetta): il primo difetto è proprio quello che il condizionamento dovrebbe correggere. Il flag `claim_as_true` è una misura diretta e gratuita del miglioramento.
3. **Valutazione umana (extra):** se si fa, conviene usare lo stesso campione, con una scala di coerenza che distingua "invertito" da "assente".

## Limiti

- 50 esempi e un solo lettore (non umano): le stime ripesate hanno intervalli ampi. Con 16 claim `false`, 4 coerenti su 16 è compatibile con un valore vero tra circa il 10% e il 50%.
- Le allucinazioni sono state cercate per parole chiave nell'articolo, non con una lettura completa. Possono mancare quelle formulate con parole diverse.
- È stato letto solo BART. Le baseline estrattive non inventano fatti per costruzione, ma possono comunque scegliere la frase sbagliata.
