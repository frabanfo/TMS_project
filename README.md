# PUBHEALTH: Verifying and Explaining Public-Health Claims

Group project for the **Text Mining and Search** course.

Given a public-health claim and the fact-checking article that examines it, the system:

1. **predicts the verdict**: `true`, `false`, `mixture` or `unproven` (**Text Classification**);
2. **generates a short explanation** of the verdict, compared with the one written by the journalist (**Text Summarization**).

## Goals

The original paper already measures explanation quality, so that is not our contribution. We study two questions:

- **Do models actually verify the claim, or do they exploit shortcuts in the data?** We compare classifiers that see the claim only, the claim plus evidence, and evidence with explicit verdict phrases masked.
- **Can the verdict be recovered from the generated explanation?** A high ROUGE score does not mean that an explanation supports the right verdict.

## Key findings

- **Evidence helps, but the claim alone carries most of the signal.** PubMedBERT reaches 0.59 macro-F1 with claim + evidence and 0.51 with the claim only. Masking explicit verdict phrases ("we rate this false") changes little: −0.02 macro-F1, not significant.
- **BART is the best summarizer by far on ROUGE** (ROUGE-L 28.1 against 17.6 for the best extractive method; 29.5 when it also reads the end of long articles). It is close to the extractive ceiling, the best possible copy of article sentences (32.3).
- **But BART often gets the verdict wrong on false claims.** From BART's explanations of `false` claims, a verdict classifier recovers `false` with F1 0.36, no better than from the claim alone. Extractive explanations reach 0.57–0.59. The cause is a learned template: BART writes "What's true: ⟨claim⟩" even when the claim is false.
- **Telling BART the verdict barely helps.** Conditioned on the gold verdict, F1 `false` rises only to 0.41, and the "What's true: ⟨claim⟩" pattern is as frequent as before. With PubMedBERT's predicted verdict the gain is not significant. Letting BART read the end of long articles, where fact-checkers state their conclusion, helps more (0.43) and also raises ROUGE.
- **ROUGE and verdict consistency disagree.** Higher ROUGE does not mean a more faithful explanation.

## Dataset

**PUBHEALTH** ([Kotonya and Toni, EMNLP 2020](https://aclanthology.org/2020.emnlp-main.623/)), on Hugging Face as [`ImperialCollegeLondon/health_fact`](https://huggingface.co/datasets/ImperialCollegeLondon/health_fact). Each example has a claim, a verdict, the fact-checking article and the journalist's explanation.

| Split      | Rows  | true  | false | mixture | unproven |
|------------|------:|------:|------:|--------:|---------:|
| train      | 9,832 | 51.6% | 30.5% | 14.6%   | 3.0%     |
| validation | 1,225 | 51.3% | 31.0% | 13.4%   | 3.3%     |
| test       | 1,235 | 48.5% | 31.4% | 16.3%   | 3.6%     |

Cleaning (`src/data.py`):

- drop rows with label `-1` or without a claim or article;
- drop duplicate claims within a split;
- drop from **train** any claim that also appears in validation or test. The test set stays the one used in the literature.

After cleaning, test has 1,233 claims.

**Protocol:** every choice (hyperparameters, epoch, generation settings) is made on validation. Each model is run on test once, with a single configuration.

## Task 1: Claim classification

**Input:** the claim plus the 5 article sentences most similar to it, selected with sentence embeddings (MiniLM). This keeps the input under 512 tokens; 72% of articles are longer.

**Models:**

- dummy baselines;
- TF-IDF + Logistic Regression / LinearSVC (`class_weight=balanced`);
- sentence embeddings + Logistic Regression;
- fine-tuned PubMedBERT.

**Metrics:** macro-F1 (primary), accuracy, per-class F1, confusion matrix.

**Test results** (macro-F1; claim + evidence unless stated otherwise):

| Model | Claim only | Claim + evidence | Evidence masked | F1 `unproven` |
|---|--:|--:|--:|--:|
| Most frequent class | – | 0.163 | – | 0.000 |
| Sentence embeddings + LR | 0.426 | 0.468 | 0.469 | 0.248 |
| TF-IDF + LinearSVC | 0.470 | 0.505 | 0.504 | 0.250 |
| TF-IDF + LR | 0.479 | 0.524 | 0.524 | 0.338 |
| **PubMedBERT** | 0.509 | **0.590** | 0.570 | 0.438 |

The paper reports 70.5 macro-F1 (SciBERT). The comparison is not direct: the published dataset is a revised version, and we remove train claims that overlap with test.

## Task 2: Explanation generation

**Input:** the claim followed by the full article. The reference is the journalist's explanation. Explanations are short (median 38 words) and mostly rewritten: in 86% of cases no sentence is copied from the article. The task is therefore largely abstractive.

**Models:**

- **Claim:** the claim itself, which measures how much ROUGE rewards mere restatement;
- **Lead-3:** the first 3 sentences of the article;
- **TextRank:** the 2 most central sentences, plus a claim-biased variant (personalized PageRank);
- **BART-base fine-tuned:** 1,024-token input, beam search, epoch and generation settings chosen on validation;
- **BART variants** (analysis 3): head + tail input, verdict conditioning, cleaner training targets.

The **extractive oracle** greedily picks the 1 or 2 article sentences with the highest ROUGE-L against the reference. It reads the answer, so it is not a system: it bounds what copying from the article can reach.

**Metrics:** ROUGE-L (primary, used for model selection), ROUGE-1/2, ROUGE-Lsum and BERTScore (MiniLM, suitable for internal comparisons only). Test differences are checked with a paired bootstrap (1,000 resamples).

**Test results:**

| Model | ROUGE-1 | ROUGE-2 | ROUGE-L | ROUGE-Lsum | BERTScore F1 |
|---|--:|--:|--:|--:|--:|
| Lead-3 | 23.1 | 6.0 | 14.4 | 19.0 | 53.2 |
| TextRank (k=2) | 25.2 | 8.3 | 16.7 | 20.6 | 55.4 |
| TextRank + claim (k=2) | 25.9 | 8.9 | 17.6 | 21.2 | 56.7 |
| Claim as explanation | 24.7 | 11.1 | 20.7 | 21.4 | 57.2 |
| BART-base | 37.8 | 17.1 | 28.1 | 32.2 | 63.4 |
| **BART head + tail** | **40.2** | **18.4** | **29.5** | **34.4** | **64.7** |
| *Extractive oracle, 1 sentence* | *33.1* | *16.5* | *27.7* | *28.9* | – |
| *Extractive oracle, 2 sentences* | *38.9* | *19.7* | *32.3* | *34.4* | – |

- All tested pairwise ROUGE-L differences are significant.
- Restating the claim beats every extractive method on ROUGE-L, so part of any system's score comes from repeating the claim.
- BART beats the claim baseline by 7.4 points [6.5, 8.3].

## Analyses

### 1. Shortcuts and leakage (Task 1)

Each classifier is trained in three variants: claim only, claim + evidence, and claim + evidence with verdict phrases masked.

- **Claim only:** reaches 86% of PubMedBERT's full macro-F1. Much of the verdict can be guessed without reading any evidence.
- **Masking:** almost no effect. TF-IDF scores are identical. PubMedBERT retrained on aggressively masked evidence loses 0.020 macro-F1 [−0.050, +0.009], which is not significant. On validation, masking has the same effect as removing the same number of random sentences.

Masking (`mask_verdicts` in `src/data.py`) works on the 5 selected sentences, without retrieving replacements and without using the label. It has three modes:

- `original`: drops explicit verdict formulas such as "We rate this…" or "Mostly False";
- `extended`: also drops contextual judgments such as "The claim is misleading", and strips editorial headings like "Our ruling:" while keeping the rest of the sentence;
- `aggressive`: drops those whole sentences plus indirect cues ("we found no evidence to support…", "hoax", "taken out of context"). On validation it changes 182 of 942 fact-checked claims and 2 of 272 news items.

`python -m src.analysis.masking` and `python -m src.analysis.pubmedbert_masking` reproduce the coverage and sensitivity results in `results/analysis/`.

### 2. Can the verdict be recovered from the explanation? (Task 2)

A TF-IDF + LR classifier is trained on the journalists' explanations, then applied unchanged to each system's explanations on test.

| Explanations | ROUGE-L | Verdict macro-F1 | Verdict F1 `false` |
|---|--:|--:|--:|
| Journalists (ceiling) | – | 0.516 | 0.539 |
| Claim only | 20.7 | 0.289 | 0.356 |
| TextRank (k=2) | 16.7 | 0.463 | **0.585** |
| BART | 28.1 | 0.426 | 0.362 |

The classifier uses TF-IDF (word uni- and bigrams) + Logistic Regression with balanced class weights, trained on the 9,796 train explanations; C = 0.3 is chosen on validation explanations.

- **Overall:** BART is no better than the extractive methods on verdict macro-F1.
- **False claims:** BART is 21 points worse on `false`, a significant difference against every extractive method. Its F1 equals the one obtained from the claim alone, so BART's explanations add no evidence that a claim is false.
- **Why:** 184 of 388 `false` claims get an explanation that reads as `mixture`, because of the "What's true / What's false" template. Among the 71 `false` claims where BART puts the claim in the "What's true" slot, 96% are read as `mixture` and none as `false`.
- **The ceiling is low.** Even the journalists' explanations reach only 0.516 macro-F1: many do not state the verdict.

### Qualitative analysis (Task 2)

We read 50 BART explanations, stratified by label, next to the journalists' ones. Automatic flags run on the full test set. The annotation was done with an LLM (Claude), with a single annotator.

- **False claims:** only 4 of 16 explanations state that the claim is false. Six invert the verdict or contradict themselves, and six take no position.
- **"What's true: ⟨claim⟩":** this pattern appears in 18% of `false` and 33% of `unproven` test claims, against 4% of `true` ones.
- **Hallucinations:** an estimated 30% of explanations contain a fact absent from the article or contradicting it. Some invert a key fact.
- **Noisy references:** an estimated 13% of the reference explanations are not explanations at all (headlines, quotes). ROUGE is meaningless on these.
- **Automatic flags:** `claim_as_true` (the claim in the "What's true" slot) is precise, with 7 of 8 flags confirmed by reading, so its test rates are a lower bound on verdict errors. `boilerplate` counts repeated formulas but does not measure genericity.

The annotated sample is in `results/summarization/qualitative/sample_bart.csv`.

### 3. BART variants

Three variants of BART-base, each changing one thing. Each is trained and gets its own generation settings on validation, then is run once on test.

| Variant | Idea |
|---|---|
| **Head + tail** (`bart_headtail`) | For long articles (34% of test) keep the start and the last 400 tokens, so fact-checkers' conclusions are not cut off. This raises from 84.7% to 94.9% the share of validation claims whose best-matching sentence is in the input. |
| **Label-conditioned** (`bart_label`) | Prepend the verdict (`verdict: false \| <claim>`). Evaluated with gold labels (oracle, an upper bound) and with PubMedBERT predictions (a realistic system). |
| **Clean targets** (`bart_min15`) | Drop training explanations under 15 words (headlines and quotes, about 10%). |

Test results against BART (paired bootstrap, 95% intervals in brackets). Verdict F1 `false` comes from the analysis 2 classifier; `claim_as_true` is the share of `false` claims with the claim in the "What's true" slot.

| Model | ROUGE-L | Δ ROUGE-L | Verdict macro-F1 | Verdict F1 `false` | Δ F1 `false` | `claim_as_true` on `false` |
|---|--:|--:|--:|--:|--:|--:|
| BART | 28.1 | – | 0.426 | 0.362 | – | 18.3% |
| **Head + tail** | **29.5** | **+1.4 [+0.8, +2.1]** | 0.454 | **0.431** | **+0.070 [+0.028, +0.112]** | 13.4% |
| Label-conditioned, gold verdict | 28.0 | −0.1 [−0.7, +0.5] | **0.464** | 0.405 | +0.044 [+0.006, +0.084] | 19.8% |
| Label-conditioned, PubMedBERT verdict | 28.1 | −0.0 [−0.6, +0.5] | 0.445 | 0.384 | +0.022 [−0.020, +0.066] | 21.6% |
| Clean targets | 26.5 | −1.6 [−2.3, −0.9] | 0.432 | 0.393 | +0.031 [−0.016, +0.081] | 16.5% |
| *TextRank (k=2), for reference* | *16.7* | – | *0.463* | *0.585* | – | – |

- **Head + tail is the best variant on every measure.** It raises ROUGE-L by 1.4 points and F1 `false` by 7 points. The gain is not due to the generation settings: on validation, the original BART does not improve with the same length penalty.
- **Verdict conditioning does not fix the template.** Even with the gold verdict in the input, BART puts a false claim in the "What's true" slot as often as before (19.8% against 18.3%), and 188 of 388 `false` explanations still read as `mixture`. The model learns to ignore the prefix: the gain in F1 `false` is small with gold labels and not significant with predicted ones. ROUGE does not change.
- **Clean targets hurt ROUGE.** Removing short explanations makes the model copy the claim more often (25.5% of `false` claims against 17.8%) and lowers ROUGE-L by 1.6 points.
- **No variant comes close to the extractive methods on F1 `false`.** The best one (0.43) is still 15 points behind TextRank (0.585). Verdict consistency remains the main weakness of abstractive explanations.

## Limitations

- **Single seed.** Every model is trained once (seed 42). Bootstrap intervals capture test-sample variability, not training variability.
- **Not directly comparable with the paper.** The dataset version, the train/test deduplication and the ROUGE implementation all differ. Our Lead-3 does not reproduce the paper's value even with their library.
- **Small `unproven` class.** It has only 45 test claims, so its F1 is unstable.
- **Verdict classifier.** It reads surface cues: it rewards the "What's true / What's false" form, and it may misread an explanation that refutes a claim without the usual phrasing.
- **Qualitative annotation.** It was done with an LLM and a single annotator on 50 examples, so the estimates have wide intervals.

## Setup

Requires Python 3.10+. Install PyTorch first, with the command for your machine from [pytorch.org](https://pytorch.org/get-started/locally/) (CUDA build on Windows with an NVIDIA GPU). Then:

```bash
python -m venv .venv
.venv\Scripts\activate            # Mac / Linux: source .venv/bin/activate
pip install -r requirements.txt
python src/data.py                # download, clean, select evidence -> data/processed/
```

## Reproducing the results

```bash
# Task 1
python -m src.classification.classification                       # classical models
python -m src.classification.run_transformers --model pubmedbert  # PubMedBERT
python -m src.metrics results/classification/*__*.csv --split test --format csv

# Task 2
python -m src.summarization.extractive --split validation         # choose k
python -m src.summarization.bart train
python -m src.summarization.bart predict --split validation       # choose generation settings
python -m src.summarization.bart predict --split test --max-length 256 --length-penalty 1.0
python -m src.metrics results/summarization/bart.csv results/summarization/claim.csv \
    --task summarization --split test --format csv --compare
python -m src.summarization.oracle                                # extractive oracle

# Analyses
python -m src.analysis.masking
python -m src.analysis.explanation_verdict
python -m src.summarization.qualitative
python -m src.summarization.run_experiments                       # BART variants, end to end
```

`run_experiments` trains the three variants, picks their generation settings on validation, predicts on test once, runs the bootstrap against BART and the qualitative flags, and finally reruns analysis 2 with every system. It needs PubMedBERT's test predictions from Task 1.

Each script documents its test-time options in its docstring. Predictions are CSV files (`claim_id,pred`) in `results/`. Model checkpoints go in `models/` and are not versioned.

## Repository structure

```
├── data/                 # not versioned: raw/ and processed/
├── notebooks/            # data exploration
├── report/               # project report (LaTeX, ACL format)
├── src/
│   ├── data.py           # loading, cleaning, evidence selection, verdict masking
│   ├── metrics.py        # shared metrics and paired bootstrap
│   ├── classification/   # Task 1
│   ├── summarization/    # Task 2
│   └── analysis/         # analyses 1-2
└── results/              # test predictions and metrics (CSV)
```

## Scope

| Level | Content | Status |
|---|---|---|
| Core | Classical baselines, PubMedBERT, Lead-3, TextRank, BART-base, analysis 1 | done |
| Second | Analysis 2, qualitative analysis | done |
| Extra | BART variants including label conditioning (analysis 3) | done |
| Not pursued | Open LLM zero/few-shot (outside the course syllabus), human evaluation, BERT-base comparison, multiple seeds | – |

## References

- Kotonya, N. and Toni, F. (2020). *Explainable Automated Fact-Checking for Public Health Claims*. EMNLP 2020.
- Zarharan, M. et al. (2024). *Tell Me Why: Explainable Public Health Fact-Checking with Large Language Models*.
