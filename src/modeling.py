"""Model helpers for the Aadhaar-ownership comparison.

Kept deliberately small and explicit: RFE with held-out scoring, a
train-and-report helper, and ROC AUC. The notebooks call the same logic
inline; this module is what scripts/run_comparison.py runs.
"""
import pandas as pd
from sklearn.feature_selection import RFE
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, f1_score,
                             roc_auc_score)

POS_LABEL = 2  # label-encoded "Yes" = has Aadhaar (see src/data.py)


def rfe_heldout_scores(x_train, y_train, x_test, y_test, max_features=None):
    """RFE sweep with F1 scored on held-out test data, not training data.

    For each feature count from 1 to ``max_features`` (default: all features),
    RFE refits logistic regression on the training set and the per-class F1
    is computed on the test set. Scoring on train — as the first draft did —
    is optimistic and cannot be compared across feature counts.

    Returns a DataFrame with columns: n_features, features, f1_class1,
    f1_class2 (class 1 = no Aadhaar, class 2 = has Aadhaar).
    """
    n_total = x_train.shape[1]
    max_features = n_total if max_features is None else min(max_features, n_total)
    rows = []
    for n in range(1, max_features + 1):
        rfe = RFE(LogisticRegression(), n_features_to_select=n)
        rfe.fit(x_train, y_train)
        features = x_train.columns[rfe.support_]
        model = LogisticRegression()
        model.fit(x_train[features], y_train)
        predicted = model.predict(x_test[features])
        f1 = f1_score(y_test, predicted, average=None)
        rows.append({
            "n_features": n,
            "features": list(features),
            "f1_class1": f1[0],
            "f1_class2": f1[1],
        })
    return pd.DataFrame(rows)


def rfe_select(x_train, y_train, n_features):
    """Fit RFE and return the selected feature names."""
    rfe = RFE(LogisticRegression(), n_features_to_select=n_features)
    rfe.fit(x_train, y_train)
    return list(x_train.columns[rfe.support_])


def train_and_report(name, model, x_train, y_train, x_test, y_test,
                     feature_names, verbose=True, zero_based_labels=False):
    """Fit a model, print its classification report, return its metrics.

    Returns a dict with the model name, test accuracy, the full
    classification report (as a dict), and the raw predictions.

    ``zero_based_labels`` is for XGBoost 2.x, which requires classes 0..n-1:
    the model is fit on y-1 and its predictions are shifted back before
    scoring, so reports stay in the repo's 1/2 label coding.
    """
    y_fit = y_train - 1 if zero_based_labels else y_train
    model.fit(x_train[feature_names], y_fit)
    predicted = model.predict(x_test[feature_names])
    if zero_based_labels:
        predicted = predicted + 1
    report = classification_report(y_test, predicted, output_dict=True)
    if verbose:
        print(f"--- {name} ---")
        print(classification_report(y_test, predicted))
    return {
        "model": name,
        "accuracy": accuracy_score(y_test, predicted),
        "report": report,
        "predictions": predicted,
    }


def roc_auc(model, x_test, y_test, feature_names):
    """ROC AUC of a fitted classifier with a no-skill (0.500) reference.

    Uses the predicted probability of the positive class (label 2 = has
    Aadhaar). Returns (model_auc, no_skill_auc).
    """
    probs = model.predict_proba(x_test[feature_names])[:, 1]
    no_skill = [0 for _ in range(len(y_test))]
    return (roc_auc_score(y_test, probs),
            roc_auc_score(y_test, no_skill))
