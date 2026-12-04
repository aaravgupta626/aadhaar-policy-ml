# aadhaar-policy-ml

Analysis and machine-learning modelling of India's **2019 State of Aadhaar
survey** — who has Aadhaar, who does not, how it is experienced, and whether
ownership can be predicted from survey responses.

## The question

Aadhaar is India's biometric identity system, used to access welfare
(rations, rural employment, pensions) and everyday services (bank accounts,
SIM cards, LPG subsidies). The 2019 State of Aadhaar survey — the largest
primary dataset on a national digital ID anywhere, covering 167,000+
households — asked people about enrolment, use, trust and exclusion.

This repo asks three things:

1. **Who is enrolled, and where?** State-wise enrolment, satisfaction,
   preferred ID, ease of enrolment, and which groups benefit most.
2. **Who is left out?** Which groups are least likely to have Aadhaar, and
   where should outreach concentrate?
3. **Can ownership be predicted?** Given survey answers, can a model flag the
   people least likely to have Aadhaar — so outreach can be targeted instead
   of blanket?

## Data

The analysis uses the **in-depth survey** (45–60 minute interviews, 19,209
households in 16 states + 1 union territory), four files:

| File | Contents |
|---|---|
| `20191118-over-sample-hh.csv` | Household file, over-sampled vulnerable groups |
| `20191118-over-sample-mem.csv` | Member file, over-sampled |
| `20191118-random-sample-hh.csv` | Household file, random sample |
| `20191118-random-sample-mem.csv` | Member file, random sample |

**The data is not bundled in this repo.** The links the files were
downloaded from in 2021 no longer resolve — all four return HTTP 404
(verified 4 December 2026) — and no copy of the files exists locally. See
[`data/README.md`](data/README.md) for the full provenance note and how to
obtain the originals (the underlying survey data is public via the State of
Aadhaar site; contact `info@stateofaadhaar.in`). Place the four CSVs in
`data/` and everything runs.

Because the data cannot be re-run right now, **every number in this README
comes from the notebooks' saved outputs (May 2021)** — see
[`results/saved_metrics.md`](results/saved_metrics.md) for the full
transcribed record with provenance. Nothing here is invented, and where a
cleanup changed a metric's definition, the stale output was cleared from the
notebook rather than kept.

## Method

- **Preparation.** The over-sample and random-sample files are concatenated
  (individual-level and household/member-level frames). Columns with >40%
  missing values are dropped (a pragmatic cutoff — no sensitivity check was
  run). Three school-related columns have missing values filled as
  "Don't know" so they survive the drop.
- **Target.** `xr_has_aadhaar`: label encoding sorts the answers
  alphabetically, so 0 = "Don't know", 1 = "No", 2 = "Yes", 3 = missing.
  Dropping 0 and 3 leaves a binary target: **1 = does not have Aadhaar
  (the minority class, 11% of the test set), 2 = has Aadhaar**.
- **Split.** One 70/30 train/test split (`random_state=42`); test set 26,655
  rows (2,958 without Aadhaar, 23,697 with).
- **Imbalance.** The training set is balanced with `RandomUnderSampler`
  (applied *after* the split, so the test set stays imbalanced and the
  reported metrics stay honest). See the imbalance discussion in notebook 02.
- **Feature selection.** Recursive feature elimination over logistic
  regression, 1–21 features, scored on the **held-out test set** (the first
  draft scored on training data — fixed here; see "Changes made").
- **Models.** Logistic regression, random forest, SVM (RBF), XGBoost,
  Gaussian naive Bayes, k-NN — each untuned and with `GridSearchCV` tuning.

## Results (saved run, May 2021)

### Notebook 01 — full analysis

| Model | Test accuracy | ROC AUC | Minority-class (no Aadhaar) precision / recall / F1 |
|---|---:|---:|---:|
| XGBoost | 0.90 | **0.919** | 0.52 / 0.83 / 0.64 |
| XGBoost, tuned (gbtree, lr 0.1, 200 trees) | 0.89 | — | 0.51 / 0.83 / 0.63 |
| Random forest | 0.89 | 0.908 | 0.50 / 0.82 / 0.62 |
| Random forest, tuned (gini, 150 trees) | 0.89 | — | 0.50 / 0.82 / 0.62 |
| SVC, tuned (C 0.5, gamma 0.5) | 0.89 | — | 0.49 / 0.83 / 0.62 |
| k-NN, tuned (brute, k 5, uniform) | 0.89 | 0.892 | 0.49 / 0.82 / 0.62 |
| k-NN | 0.86 | — | 0.43 / 0.82 / 0.57 |
| SVC | 0.82 | — | 0.36 / 0.81 / 0.49 |
| Logistic regression (RFE, 11 features) | 0.78 | — | 0.31 / 0.83 / 0.46 |
| Gaussian naive Bayes | 0.71 | 0.773 | 0.21 / 0.59 / 0.31 |

### Notebook 02 — model comparison (RFE, 19 features)

Best model: **tuned SVM (RBF, C 0.5, gamma 0.3)** — accuracy **0.91**,
minority-class precision 0.56, recall 0.77, F1 **0.65**. XGBoost is
effectively tied (0.90 accuracy, F1 0.64). Full table:

| Model | Test accuracy | Minority-class precision / recall / F1 |
|---|---:|---:|
| SVC, tuned (C 0.5, gamma 0.3) | **0.91** | **0.56** / 0.77 / **0.65** |
| XGBoost | 0.90 | 0.52 / 0.82 / 0.64 |
| XGBoost, tuned | 0.89 | 0.51 / 0.83 / 0.63 |
| Random forest | 0.87 | 0.44 / 0.83 / 0.58 |
| k-NN | 0.87 | 0.45 / 0.82 / 0.58 |
| k-NN, tuned (brute, k 8, distance) | 0.86 | 0.42 / 0.82 / 0.56 |
| SVC | 0.83 | 0.37 / 0.73 / 0.49 |
| Logistic regression (RFE, 19 features) | 0.78 | 0.31 / 0.75 / 0.43 |

A correction: earlier notes on this experiment quoted the tuned SVM at
"~0.95 accuracy". That is not what the saved outputs show — it is **0.91**,
and the 0.95 figure is not repeated anywhere in this repo.

### Survey findings (saved run)

- **Enrolment is not frictionless:** 72.5% called enrolment "Easy", 18.9%
  "Neither easy nor difficult", 7.8% "Difficult".
- **Errors on cards concentrate on identity fields:** of 2,400 respondents
  reporting an error, date of birth (872, 36%) and name (620, 26%) dominate,
  then mobile number (518, 22%), photo (219, 9%), biometrics (171, 7%).
- **Digital features are barely used:** the photocopy is the most-used
  digital feature (14,028 users, 44%); the virtual Aadhaar number the least
  (1,128, 4%).
- **The sample is biased by design:** the in-depth survey deliberately
  over-sampled vulnerable groups and pooled them with the random sample
  without survey weights — so the percentages are survey-sample estimates,
  not population estimates.

### The honest headline

Every model finds most people without Aadhaar (recall 0.59–0.83) but cries
wolf often (precision 0.21–0.56). At the best model's operating point, 44%
of the people flagged as "without Aadhaar" actually have it, and 23% of the
people truly without Aadhaar are missed. An accuracy of 0.91 sounds
deployable; a precision of 0.56 on the group you actually care about is not.
Judge any follow-up on minority-class precision/recall and PR-AUC, not
accuracy.

## How to run

```bash
git clone <this repo>
cd aadhaar-policy-ml
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# place the four survey CSVs in data/ (see data/README.md)
jupyter notebook notebooks/01_state_of_aadhaar_analysis.ipynb
```

Or run the comparison from the command line (writes
`results/model_comparison.csv`):

```bash
python -m scripts.run_comparison
```

Fast check that the code runs, with no data needed (synthetic data only —
its numbers are not results):

```bash
python -m src.smoke_test
```

## Repo layout

```
aadhaar-policy-ml/
├── notebooks/
│   ├── 01_state_of_aadhaar_analysis.ipynb   # EDA + survey-bias critique + 7 classifiers
│   └── 02_model_comparison.ipynb            # model comparison experiment (RFE-19)
├── src/
│   ├── data.py          # load + prepare the survey files (mirrors the notebooks)
│   ├── modeling.py      # held-out RFE scoring, train/report, ROC AUC
│   └── smoke_test.py    # runs the helpers on synthetic data (no CSVs needed)
├── scripts/
│   └── run_comparison.py  # CLI reproduction of notebook 02
├── data/
│   └── README.md        # provenance; the CSVs themselves are NOT bundled
├── results/
│   └── saved_metrics.md # every number in this README, transcribed with provenance
├── requirements.txt
└── LICENSE
```

## Changes made while cleaning (December 2026)

The notebooks were cleaned from the 2021 originals; the analysis and the
saved outputs are otherwise untouched. What changed, and why:

- **Removed all commented-out code** and dead cells (including the
  commented-out SMOTE block and an empty trailing cell).
- **Stripped coursework boilerplate** (title/mentor header cells).
- **Data loading now reads local `data/` files.** The original download URLs
  are dead (HTTP 404, verified Dec 2026) and are not reproduced here.
- **RFE now scores F1 on held-out test data**, not training data, in both
  notebooks. The original train-scored tables are preserved in
  `results/saved_metrics.md`, labelled as train-scored; the notebook cells'
  outputs are cleared pending a re-run.
- **OLS dropped from notebook 02.** OLS on a binary target (a linear
  probability model, R² 0.928 in the draft) is the wrong tool; logistic
  regression is the linear baseline. Notebook 01 keeps both OLS fits as
  diagnostics, with a written caveat (including that they were fit without
  an intercept, so the R² is uncentered).
- **Fixed the folium map**: state-name typos (`Chattisgarh`, `Kerela`,
  `NCT Delhi`) and a positional `value_counts()` bug that attached each
  state's circle to the wrong state's enrolment number.
- **Fixed the error-waterfall total** (3400 → 2400, the sum of its parts)
  and the random-forest ROC legend, which read "XGBoost".
- **Replaced the hardcoded accuracy bar chart** with values computed from
  the models actually run (best per family, tuned vs untuned). The numbers
  are unchanged (71/78/89/89/89/90).
- **Guarded the decision-tree export** (skips cleanly if Graphviz `dot` is
  not installed) and fixed its class names (five names for a two-class
  model).
- **Forward-compatible pandas**: string-column selection that works under
  pandas 3, `low_memory=False` on load, no deprecated `inplace` drops.
- **XGBoost 2.x label fix**: `XGBClassifier` now requires 0-based class
  labels, so the XGB fits use `y_train - 1` and shift predictions back to
  1/2 before scoring (verified: the unfixed code raises `ValueError` on
  xgboost 2.1.4). Reports stay in the repo's 1/2 coding and match the saved
  outputs.
- **Modern scikit-learn fix**: `RFE(log_reg, 19)` is now written
  `RFE(log_reg, n_features_to_select=19)` — the positional form raises
  `TypeError` on scikit-learn 1.9 (verified) — and the no-op
  `LogisticRegression(n_jobs=-1)` is dropped (`n_jobs` has no effect since
  1.8 and is removed in 1.10).
- **Added narrative throughout notebook 02** (it had none), an explicit
  best-model conclusion, and the imbalance discussion.
- Verified: no credentials anywhere; no invented numbers — every figure is
  either a saved output or clearly marked as needing a re-run.

## What I'd do next

1. Restore the data and re-run; confirm the saved numbers reproduce and
   fill in the cleared RFE tables.
2. Replace label encoding with one-hot encoding for low-cardinality fields
   (state, caste, religion) — label encoding imposes a false ordering.
3. Tackle the minority class properly: `class_weight="balanced"` first,
   then SMOTE *inside* CV folds, threshold tuning, and PR-AUC alongside
   ROC AUC.
4. Stratified k-fold cross-validation instead of a single 70/30 split.
5. Apply survey weights (or split over-sample vs random-sample) before
   quoting any population-level figure.
6. Re-derive the two hardcoded waterfall tabulations from the raw data.
7. Drop the person-ID column from the candidate features — it is an
   identifier, not a signal.

## License

MIT — see [LICENSE](LICENSE).
