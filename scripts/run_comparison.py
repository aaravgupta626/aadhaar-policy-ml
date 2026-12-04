"""Reproduce the notebook-02 model comparison from the command line.

    python -m scripts.run_comparison [--data-dir data] [--output results/model_comparison.csv]

Runs the full pipeline on the four survey CSVs: preparation, RFE with
held-out scoring (19 features), then logistic regression, XGBoost, random
forest, SVM and k-NN, each untuned and grid-searched, with ROC AUC for the
tree/neighbour models. Prints every classification report and writes a
one-row-per-model summary CSV.

Requires the survey CSVs in data/ (see data/README.md). For a fast check
that the code itself runs, use `python -m src.smoke_test` instead — it runs
the same helpers on synthetic data and needs no survey files.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import data as aadhaar_data  # noqa: E402
from src import modeling  # noqa: E402

N_RFE_FEATURES = 19


def grid_search(model, param_grid, x_train, y_train, zero_based_labels=False):
    y_fit = y_train - 1 if zero_based_labels else y_train
    grid = GridSearchCV(model, param_grid)
    grid.fit(x_train, y_fit)
    print("best params:", grid.best_params_)
    return grid.best_estimator_


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=None,
                        help="directory holding the four survey CSVs")
    parser.add_argument("--output", default="results/model_comparison.csv",
                        help="where to write the per-model summary CSV")
    args = parser.parse_args()

    _, family = aadhaar_data.load_survey(args.data_dir)
    family = aadhaar_data.fill_known_nans(family)
    family = aadhaar_data.drop_sparse_columns(family)
    x_train, x_test, y_train, y_test, _ = aadhaar_data.prepare_model_frame(family)
    print(f"train: {x_train.shape}, test: {x_test.shape}")
    print(f"test class counts: {y_test.value_counts().to_dict()} "
          "(1 = no Aadhaar, 2 = has Aadhaar)")

    features = modeling.rfe_select(x_train, y_train, N_RFE_FEATURES)
    print(f"RFE selected {len(features)} features: {features}")
    x_train_rfe = x_train[features]
    x_test_rfe = x_test[features]

    results = []

    def run(name, model, with_roc=False, zero_based_labels=False):
        result = modeling.train_and_report(
            name, model, x_train_rfe, y_train, x_test_rfe, y_test, features,
            zero_based_labels=zero_based_labels)
        row = {"model": name, "accuracy": result["accuracy"]}
        for cls in ("1", "2"):
            row[f"class{cls}_precision"] = result["report"][cls]["precision"]
            row[f"class{cls}_recall"] = result["report"][cls]["recall"]
            row[f"class{cls}_f1"] = result["report"][cls]["f1-score"]
        if with_roc:
            auc, _ = modeling.roc_auc(model, x_test, y_test, features)
            print(f"{name}: ROC AUC={auc:.3f}")
            row["roc_auc"] = auc
        results.append(row)
        return result

    run("Logistic Regression (RFE-19)", LogisticRegression())
    run("XGBoost", XGBClassifier(), zero_based_labels=True)
    tuned_xgb = grid_search(
        XGBClassifier(gamma=0),
        {"booster": ["gbtree", "gblinear"], "nthread": [50, 78],
         "learning_rate": [0.1, 0.01, 0.5], "n_estimators": [100, 150, 200]},
        x_train_rfe, y_train, zero_based_labels=True)
    run("XGBoost (tuned)", tuned_xgb, with_roc=True, zero_based_labels=True)
    run("Random Forest", RandomForestClassifier(n_jobs=-1))
    run("SVC", SVC(kernel="rbf"))
    tuned_svc = grid_search(
        SVC(kernel="rbf"),
        {"gamma": [0.001, 0.3, 0.5], "C": [0.5, 100, 300]},
        x_train_rfe, y_train)
    run("SVC (tuned)", tuned_svc)
    run("k-NN", KNeighborsClassifier())
    tuned_knn = grid_search(
        KNeighborsClassifier(),
        {"weights": ["uniform", "distance"], "n_neighbors": [3, 5, 8],
         "algorithm": ["ball_tree", "kd_tree", "brute"]},
        x_train_rfe, y_train)
    run("k-NN (tuned)", tuned_knn)

    summary = pd.DataFrame(results).sort_values("accuracy", ascending=False)
    print("\n" + summary.to_string(index=False))
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out, index=False)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
