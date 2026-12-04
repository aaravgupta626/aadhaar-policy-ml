"""Smoke test: verify the repo's data-prep and modelling code runs.

Runs the same helpers the notebooks and scripts/run_comparison.py use, but
on a small synthetic survey-like frame - no Aadhaar CSVs needed. This proves
the code paths work (encoding, split, undersampling, held-out RFE scoring,
model training, ROC AUC). It proves nothing about Aadhaar: the numbers it
prints are from random synthetic data and must never be quoted as results.

    python -m src.smoke_test
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import data as aadhaar_data  # noqa: E402
from src import modeling  # noqa: E402


def synthetic_family(n=4000, seed=0):
    """A small frame shaped like the survey's household/member file."""
    rng = np.random.default_rng(seed)
    states = ["Bihar", "Kerala", "Maharashtra", "Uttar Pradesh"]
    has = rng.choice(["Yes", "No", "Don't know", np.nan],
                     size=n, p=[0.70, 0.20, 0.05, 0.05])
    df = pd.DataFrame({
        "xr_person_id": [f"P{i}" for i in range(n)],
        "zh_state": rng.choice(states, size=n),
        "zh_state_district": rng.choice(["D1", "D2", "D3"], size=n),
        "zh_urban_rural2": rng.choice(["Urban", "Rural"], size=n),
        "xh_urban_rural": rng.choice(["Urban", "Rural"], size=n),
        "xr_gender_final": rng.choice(["Male", "Female"], size=n),
        "zr_elderly": rng.choice(["Yes", "No"], size=n, p=[0.15, 0.85]),
        "zh_laborer": rng.choice(["Yes", "No"], size=n, p=[0.3, 0.7]),
        "zh_caste": rng.choice(["SC", "ST", "OBC", "General"], size=n),
        "zh_religion": rng.choice(["Hindu", "Muslim", "Other"], size=n),
        "zr_age_bucket1": rng.choice(["Yes", "No"], size=n),
        "zr_age_bucket2": rng.choice(["Yes", "No"], size=n),
        "xr_has_aadhaar": has,
    })
    # Make the target mildly predictable from a couple of fields.
    mask = (df["zr_elderly"] == "Yes") | (df["zh_state"] == "Bihar")
    df.loc[mask, "xr_has_aadhaar"] = np.where(
        rng.random(mask.sum()) < 0.6, "No", "Yes")
    return df


def main():
    family = synthetic_family()
    print(f"synthetic frame: {family.shape}")

    x_train, x_test, y_train, y_test, cols = aadhaar_data.prepare_model_frame(family)
    print(f"train: {x_train.shape} (balanced: {y_train.value_counts().to_dict()}), "
          f"test: {x_test.shape} {y_test.value_counts().to_dict()}")
    assert set(y_train.unique()) == {1, 2}, "target should be binary 1/2 after prep"
    assert len(y_train[y_train == 1]) == len(y_train[y_train == 2]), \
        "undersampled train must be balanced"

    rfe = modeling.rfe_heldout_scores(x_train, y_train, x_test, y_test,
                                      max_features=4)
    print(rfe[["n_features", "f1_class1", "f1_class2"]].to_string(index=False))
    assert list(rfe["n_features"]) == [1, 2, 3, 4]

    features = modeling.rfe_select(x_train, y_train, 4)
    print("RFE-4 features:", features)
    modeling.train_and_report("LogReg (smoke)", LogisticRegression(),
                              x_train, y_train, x_test, y_test, features)
    result = modeling.train_and_report("XGB (smoke)", XGBClassifier(n_estimators=50),
                                       x_train, y_train, x_test, y_test, features,
                                       zero_based_labels=True)
    auc, _ = modeling.roc_auc(
        XGBClassifier(n_estimators=50).fit(x_train[features], y_train - 1),
        x_test, y_test, features)
    print(f"smoke ROC AUC: {auc:.3f} (synthetic data - not a result)")
    assert 0.0 < result["accuracy"] <= 1.0

    try:
        aadhaar_data.find_data_dir(start="/tmp")
    except FileNotFoundError as e:
        print("missing-data error OK:", str(e)[:80], "...")

    print("\nSMOKE TEST PASSED")


if __name__ == "__main__":
    main()
