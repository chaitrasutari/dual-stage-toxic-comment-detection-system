# Dual-Stage Toxic Comment Detection

Toxic comment detection on the combined Jigsaw datasets, 1.96 million comments.
A cheap binary classifier decides whether a comment is toxic at all, and only
the comments it flags go to a second model that assigns the subtype. Most
traffic is clean, so the second stage runs on a small fraction of it.

```
comment ──> stage 1: toxic or not ──┬── not toxic ──> done
                                    └── toxic ──> stage 2: which subtype
```

**Live demo:** paste a comment and watch both stages run — see `demo/`, which
loads the committed pipelines and needs no dataset.

A team project. Contributors are listed in the commit history; this fork
contains the baseline models, the advanced neural models, and the bias and
fairness notebook.

## Notebooks

| Notebook | What it does |
|---|---|
| `jigsaw_datasets_combiner.ipynb` | Downloads and merges the Jigsaw sets into 1,964,445 rows: 159,571 original and 1,804,874 from the unintended-bias set. Cleans, tokenizes with spaCy, removes duplicates |
| `jigsaw_toxic_comment_classification.ipynb` | Baselines: logistic regression, Naive Bayes, random forest and XGBoost, binary and multi-label |
| `jigsaw_unintended_bias.ipynb` | The two-stage model itself, with subgroup and fairness checks |
| `jigsaw_toxic_comment_classification_advanced.ipynb` | Neural models on GloVe 300d vectors plus engineered text features |
| `Project_toxic_Comment_detection_final_all_data_2(1).ipynb` | Combined run over the full dataset |

## Data

The Jigsaw CSVs are committed under `raw_data/`, about 134 MB of them, and
`raw_data/README.md` and `processed_data/README.md` also hold the download
links. Kaggle's competition rules restrict redistributing the data, so those
files are better removed and fetched by the combiner notebook instead; the
notebook already downloads them.

```bash
pip install pandas gdown nltk spacy tqdm scikit-learn xgboost tensorflow gensim tabulate
python -m spacy download en_core_web_sm
# then run notebooks/jigsaw_datasets_combiner.ipynb first
```

The saved classifiers are in `models/`, as joblib files.

## Measured results

Taken from the notebook outputs in this repository, not from memory. The data
is heavily imbalanced: about 6 per cent of comments are toxic.

**Stage 1, binary, full 1.96M comments** (two-stage model, `jigsaw_unintended_bias`):

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Not toxic | 0.99 | 0.91 | 0.95 | 1,842,713 |
| Toxic | 0.38 | 0.82 | 0.52 | 121,732 |
| Accuracy | | | 0.91 | |
| Weighted average | 0.95 | 0.91 | 0.92 | |

**Read that weighted average carefully.** The 0.92 is dominated by the
non-toxic class, which is 94 per cent of the data. The number that matters for
this task is the toxic class: **F1 0.52**, with recall 0.82 and precision 0.38.
The model catches most toxic comments and flags roughly two clean ones for every
toxic one it finds, which suits a screening stage feeding human review but not
automatic deletion.

**Stage 2, subtype, on genuinely toxic validation comments:** accuracy 0.70,
macro F1 0.60. Best on `insult`, F1 0.83. Weakest on `severe_threat`, F1 0.51,
with only 542 examples. Run on everything stage 1 flags, accuracy falls to 0.50,
because the false positives have no true subtype.

**Single-stage baselines, toxic class F1:**

| Model | Accuracy | Toxic F1 |
|---|---|---|
| Logistic regression, TF-IDF | 0.957 | 0.57 |
| Naive Bayes | 0.943 | 0.20 |

**Neural models, GloVe 300d plus engineered features:**

| Model | Accuracy | F1 |
|---|---|---|
| Dense network, binary, threshold tuned to 0.24 | 0.919 | 0.53 |
| Same, with balanced class weights, threshold 0.71 | 0.920 | 0.53 |
| Dense network, multi-label, per-label thresholds | — | micro 0.37, macro 0.33 |

The neural models did not beat TF-IDF logistic regression here. Averaged GloVe
vectors discard word order, which is exactly what distinguishes an insult from a
quotation of one. A fine-tuned transformer would be the next thing to try.

## What was learned

- Class weights barely moved the result once the decision threshold was tuned;
  the threshold did the real work. Balancing and thresholding address the same
  imbalance twice.
- The rare labels stay hard. `threat` has 114 validation examples and lands at
  F1 0.12, so no amount of threshold tuning fixes a label that scarce.
- Accuracy is the wrong headline on this data. A model predicting "not toxic"
  for everything scores about 0.94.

## Limits

- Two stages mean stage 1's misses are final: a toxic comment it clears never
  reaches stage 2.
- The fairness work is subgroup reporting on the unintended-bias labels, not
  mitigation; no reweighting or adversarial debiasing is applied.
- The merged dataset mixes two labelling schemes, one per-category and one
  continuous, thresholded at 0.5. That boundary is a modelling choice, and a
  different cut would change every number above.
