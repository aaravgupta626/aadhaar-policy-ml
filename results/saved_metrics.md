# Saved metrics — transcribed from the notebooks' saved outputs

Every number in the repo README comes from here. Nothing in this file is
from a re-run: the source data is unavailable (see `data/README.md`), so
these are the **original May 2021 runs**, transcribed verbatim from the
saved notebook outputs. Where a cleanup changed a metric's definition, the
original value is kept here and labelled.

Conventions: class 1 = does **not** have Aadhaar (minority), class 2 = has
Aadhaar. Test set in both notebooks: 26,655 rows (class 1: 2,958;
class 2: 23,697). Precision / recall / F1 below are for class 1 unless
stated. Accuracy is overall test accuracy.

## Notebook 01 — `01_state_of_aadhaar_analysis.ipynb` (saved run, 10 May 2021)

RFE: 11 features. Models below were fit on the RFE-11 feature set.

| Model | Accuracy | ROC AUC | Class-1 P / R / F1 | Class-2 P / R / F1 | Notes |
|---|---:|---:|---:|---:|---|
| Logistic regression | 0.78 | — | 0.31 / 0.83 / 0.46 | 0.97 / 0.77 / 0.86 | RFE-11 |
| Random forest | 0.89 | 0.908 | 0.50 / 0.82 / 0.62 | 0.98 / 0.90 / 0.93 | |
| Random forest, tuned | 0.89 | — | 0.50 / 0.82 / 0.62 | 0.98 / 0.90 / 0.93 | best: `{'criterion': 'gini', 'n_estimators': 150}` |
| SVC | 0.82 | — | 0.36 / 0.81 / 0.49 | 0.97 / 0.82 / 0.89 | RBF, untuned |
| SVC, tuned | 0.89 | — | 0.49 / 0.83 / 0.62 | 0.98 / 0.89 / 0.93 | best: `{'C': 0.5, 'gamma': 0.5}` |
| XGBoost | 0.90 | 0.919 | 0.52 / 0.83 / 0.64 | 0.98 / 0.90 / 0.94 | |
| XGBoost, tuned | 0.89 | — | 0.51 / 0.83 / 0.63 | 0.98 / 0.90 / 0.94 | best: `{'booster': 'gbtree', 'learning_rate': 0.1, 'n_estimators': 200, 'nthread': 50}` |
| Gaussian naive Bayes | 0.71 | 0.773 | 0.21 / 0.59 / 0.31 | 0.93 / 0.72 / 0.82 | |
| k-NN | 0.86 | 0.892 | 0.43 / 0.82 / 0.57 | 0.98 / 0.86 / 0.92 | |
| k-NN, tuned | 0.89 | — | 0.49 / 0.82 / 0.62 | 0.98 / 0.90 / 0.93 | best: `{'algorithm': 'brute', 'n_neighbors': 5, 'weights': 'uniform'}` |

OLS diagnostics (kept in notebook 01 with a caveat — linear probability
model, fit **without an intercept**, so R² is uncentered):
- All features: R² (uncentered) 0.928, n = 14,068 (undersampled train).
- RFE-11 features: R² (uncentered) 0.924.
- VIF: all features < 7.5 except the constant (119.5); age buckets
  5.2–7.5, elderly/laborer/migrant ~3.4–3.9. No severe multicollinearity
  among the kept features.

RFE sweep (notebook 01, **train-scored F1 — optimistic, superseded**):
the original table scored F1 on training data, e.g. 11 features:
[0.807, 0.798]; 19 features: [0.768, 0.778]; 1 feature
(`zr_age_bucket3`): [0.640, 0.687]. Preserved here for reference only.
The cleaned notebook scores RFE on held-out data instead; its output is
cleared pending a re-run with restored data.

## Notebook 02 — `02_model_comparison.ipynb` (saved run, 9 May 2021)

RFE: 19 features. No ROC AUCs were computed in this notebook.

| Model | Accuracy | Class-1 P / R / F1 | Class-2 P / R / F1 | Notes |
|---|---:|---:|---:|---|
| Logistic regression | 0.78 | 0.31 / 0.75 / 0.43 | 0.96 / 0.79 / 0.87 | RFE-19 |
| XGBoost | 0.90 | 0.52 / 0.82 / 0.64 | 0.98 / 0.91 / 0.94 | |
| XGBoost, tuned | 0.89 | 0.51 / 0.83 / 0.63 | 0.98 / 0.90 / 0.94 | best: `{'booster': 'gbtree', 'learning_rate': 0.1, 'n_estimators': 200, 'nthread': 78}` |
| Random forest | 0.87 | 0.44 / 0.83 / 0.58 | 0.98 / 0.87 / 0.92 | |
| SVC | 0.83 | 0.37 / 0.73 / 0.49 | 0.96 / 0.84 / 0.90 | RBF, untuned |
| SVC, tuned | **0.91** | **0.56** / 0.77 / **0.65** | 0.97 / 0.93 / 0.95 | best: `{'C': 0.5, 'gamma': 0.3}` |
| k-NN | 0.87 | 0.45 / 0.82 / 0.58 | 0.97 / 0.88 / 0.92 | |
| k-NN, tuned | 0.86 | 0.42 / 0.82 / 0.56 | 0.97 / 0.86 / 0.91 | best: `{'algorithm': 'brute', 'n_neighbors': 8, 'weights': 'distance'}` |

OLS (dropped from notebook 02; value from the removed draft output):
R² (uncentered) 0.928, n = 14,068. Removed because OLS on a binary target
is methodologically unsound — see notebook 02.

RFE sweep (notebook 02, **train-scored F1 — optimistic, superseded**):
same values as notebook 01 (identical preparation and split), e.g.
19 features: [0.768, 0.778]. Preserved here for reference only.

## Survey EDA figures (notebook 01 saved outputs)

- Enrolment ease: Easy 72.5%, Neither easy nor difficult 18.9%,
  Difficult 7.8%, Don't know 0.8%.
- Card errors (n = 2,400 reporting an error; hardcoded tabulation in the
  notebook — re-derive when data is restored): DOB 872 (36%), Name 620
  (26%), Mobile 518 (22%), Photo 219 (9%), Biometrics 171 (7%).
- Digital-feature use (hardcoded tabulation): Photocopy 14,028 (44%),
  Fingerprint 7,728 (24%), QR code 4,711 (15%), OTP 2,042 (6%),
  Iris scan 2,320 (7%), Virtual Aadhaar number 1,128 (4%);
  total 31,957 (100%).
- Welfare-service denial chart covers 22,115 responses.

## Corrections to earlier notes

- The tuned SVM in notebook 02 was previously quoted at "~0.95 accuracy".
  The saved output shows **0.91**. The 0.95 figure is wrong and appears
  nowhere in this repo except this correction.
- In notebook 01 the tuned XGBoost (0.89) scores slightly *worse* than the
  untuned XGBoost (0.90) on accuracy; the same holds for tuned k-NN in
  notebook 02 (0.86 vs 0.87 untuned). Grid search on a single split can
  overfit the validation choice — noted, not hidden.
