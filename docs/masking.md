# Quanto dipende il classificatore dalle frasi di verdetto?

Usare `extended` come filtro principale e `aggressive` come prova di sensibilità. Il primo cerca di preservare i fatti, il secondo misura anche l'effetto di perdere contesto editoriale. Entrambi lavorano sulle stesse cinque frasi già selezionate, senza recuperare frasi sostitutive e senza usare l'etichetta.

| Modalità | Trattamento di «Our ruling: The post cites a 2019 study.» | Altre regole |
|---|---|---|
| `original` | Frase invariata | Rimuove formule come «We rate…» e «Mostly False». È il default storico. |
| `extended` | Conserva «The post cites a 2019 study.» | Aggiunge giudizi contestualizzati come «The claim is misleading». |
| `aggressive` | Elimina tutta la frase | Include indizi come «We found no evidence to support…», «hoax» e «taken out of context». |

Le nuove regole non eliminano parole isolate come «false» all'interno di «false positive». Il filtro aggressivo può comunque rimuovere citazioni, fatti o valutazioni scientifiche pertinenti. Una frase intercettata è un candidato da verificare. La frequenza degli interventi non misura direttamente il leakage.

## Uso

```python
from src.data import load_clean, mask_verdicts

df = load_clean("train")
for mode in ("extended", "aggressive"):
    df[f"evidence_masked_{mode}"] = mask_verdicts(df["evidence"], mode=mode)
```

Per riprodurre l'analisi dalla radice del progetto, eseguire `python -m src.analysis.masking`. I parquet e le predizioni precedenti rimangono invariati. In `data/processed/masking_review_{train,validation}.csv` sono disponibili le frasi prima e dopo l'intervento, con motivo e claim_id.

- [Copertura](../results/analysis/masking_coverage.csv). `changed` include le intestazioni abbreviate, `rows_with_drops` conta le righe che perdono almeno una frase, `dropped_sentences` conta le frasi intere eliminate. Si ignorano le sole variazioni degli spazi. I motivi contano gli interventi sulle frasi, con un solo motivo per frase.
- [Sensibilità](../results/analysis/masking_sensitivity.csv). Una sola regressione logistica con TF-IDF, C = 0,1 come nella baseline con evidenza intera, viene addestrata sul train originale. Si varia soltanto l'evidenza in validation. Il controllo casuale elimina per ogni riga lo stesso numero di frasi del filtro aggressivo, con 10 semi. Il numero di parole eliminate può differire.

## Come interpretare la prova

In validation il filtro aggressivo modifica 182 dei 942 esempi con fact-checker e 2 delle 272 notizie di agenzia. Riportare la copertura separatamente evita di confondere l'effetto dello stile editoriale con quello del verdetto. I due esempi di train in cui l'evidenza si svuota conservano il claim e l'etichetta.

Prima di fissare il protocollo, controllare sul train un campione per motivo e un campione di frasi rimaste. Distinguere verdetti sul claim, intestazioni, citazioni e fatti utili. Per un confronto tra modelli riaddestrati, applicare lo stesso filtro ai tre split con nomi separati per dati, embedding, checkpoint e risultati. Scegliere i parametri su validation e riservare il test al confronto finale.

## PubMedBERT

Per isolare l'effetto sullo stesso modello, `python -m src.analysis.pubmedbert_masking` usa il checkpoint con evidenza intera, riproduce le predizioni di validation e confronta i filtri con dieci rimozioni casuali. Produce le [metriche](../results/analysis/pubmedbert_masking_sensitivity.csv) e le [predizioni per claim](../results/analysis/pubmedbert_masking_validation.csv).

Il riaddestramento è completo per `aggressive`. Per `extended` è disponibile solo la prova su validation a modello fisso. Il fine-tuning è stato interrotto prima della fine della prima epoca.

Il protocollo di fine-tuning parte dai pesi preaddestrati. Il learning rate è fissato a `2e-5`, selezionato tra `2e-5` e `3e-5` sul validation set con evidenza intera. Si sceglie l'epoca con macro-F1 di validation più alta fra quattro epoche. Si usa il seed 42 e un batch effettivo di 16. La prova aggiuntiva con `3e-5` per `aggressive` è stata interrotta prima della prima valutazione e non entra nel confronto.

```bash
python -m src.classification.run_transformers --model pubmedbert --variant claim_evidence_masked_aggressive --fixed-lr 2e-5
# Facoltativo, per completare anche extended
python -m src.classification.run_transformers --model pubmedbert --variant claim_evidence_masked_extended --fixed-lr 2e-5
python -m src.analysis.compare_masking
```

L'ultimo comando confronta le predizioni già salvate. Nel [confronto](../results/analysis/pubmedbert_masking_comparison.csv) le differenze di macro-F1 sono calcolate rispetto all'evidenza intera nello stesso split. Gli intervalli al 95% usano 10.000 campioni bootstrap appaiati per claim. Descrivono la variabilità legata agli esempi osservati, senza stimare quella tra diversi seed di training. Le differenze sul test includono l'effetto del riaddestramento e della scelta dell'epoca.
