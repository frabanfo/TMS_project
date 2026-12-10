"""Metriche comuni, usate da tutti i modelli.

Classificazione: macro-F1 (principale), accuracy, F1 per classe
(quella di `unproven` sempre riportata a parte), matrice di confusione.

Summarization: ROUGE-1/2/L e BERTScore.

Formato delle predizioni, uguale per tutti:
    results/classification/<modello>__<variante>.csv   colonne: claim_id, pred
    results/summarization/<modello>.csv                colonne: claim_id, pred
dove <variante> è claim_only, claim_evidence oppure claim_evidence_masked (analisi 1).
"""
