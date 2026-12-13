"""
19BIO112 - Grapevine Downy Mildew Resistance Prediction
Additional model: Ordinal Logistic Regression (proportional-odds model)

This is an additional model; it does not overwrite grapevine_resistance.py.
Keep this file beside phenotype_differenciation_dataset.csv.

Install:
    python -m pip install pandas numpy matplotlib seaborn scikit-learn statsmodels

Run:
    python grapevine_ordinal_model.py

Target: oiv (observed score)
Inputs: gen (genotype), dpi (days post inoculation)
p_oiv is intentionally excluded because it is already a prediction field.
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    confusion_matrix,
)
from statsmodels.miscmodels.ordinal_model import OrderedModel

DATA_FILE = Path("phenotype_differenciation_dataset.csv")
OUTPUT_DIR = Path("ordinal_outputs")
RANDOM_STATE = 42
OIV_SCORES = [1, 3, 5, 7, 9]


def main():
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            "Dataset not found. Put phenotype_differenciation_dataset.csv "
            "in the same folder as grapevine_ordinal_model.py."
        )

    # The downloaded dataset is semicolon-separated.
    df = pd.read_csv(DATA_FILE, sep=";")
    print("Dataset shape:", df.shape)
    print("Columns:", df.columns.tolist())

    required = ["experiment", "inoc", "gen", "cpm", "plaque", "dpi", "oiv"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            f"Missing columns: {missing}. Found: {df.columns.tolist()}"
        )

    data = df[required].copy()
    data["dpi"] = pd.to_numeric(data["dpi"], errors="coerce")
    data["oiv"] = pd.to_numeric(data["oiv"], errors="coerce")
    data = data.dropna(
        subset=["experiment", "inoc", "gen", "cpm", "plaque", "dpi", "oiv"]
    ).copy()
    data = data[data["oiv"].isin(OIV_SCORES)].copy()

    if data.empty:
        raise ValueError("No rows with OIV scores 1, 3, 5, 7, or 9 were found.")

    # Group repeated observations from the same leaf-disc unit together.
    group_columns = ["experiment", "inoc", "gen", "cpm", "plaque"]
    groups = data[group_columns].astype(str).agg("|".join, axis=1)

    # One grouped holdout split, matching the earlier model experiment.
    splitter = GroupShuffleSplit(
        n_splits=1, test_size=0.20, random_state=RANDOM_STATE
    )
    train_idx, test_idx = next(
        splitter.split(data[["gen", "dpi"]], data["oiv"], groups=groups)
    )
    train = data.iloc[train_idx].copy()
    test = data.iloc[test_idx].copy()

    overlap = set(groups.iloc[train_idx]) & set(groups.iloc[test_idx])
    if overlap:
        raise RuntimeError("A leaf-disc group appears in both train and test.")

    print("Training rows:", len(train))
    print("Testing rows:", len(test))
    print("Overlapping disc groups:", len(overlap))
    print("Training OIV counts:\n", train["oiv"].value_counts().sort_index())
    print("Testing OIV counts:\n", test["oiv"].value_counts().sort_index())

    # OrderedModel requires an ordered categorical target.
    y_train = pd.Series(
        pd.Categorical(train["oiv"], categories=OIV_SCORES, ordered=True),
        index=train.index,
        name="oiv",
    )

    # One-hot encode genotype. Drop one reference genotype and do not add
    # a constant: OrderedModel estimates its own threshold parameters.
    X_train = pd.get_dummies(
        train[["gen", "dpi"]],
        columns=["gen"],
        drop_first=True,
        dtype=float,
    )
    X_test = pd.get_dummies(
        test[["gen", "dpi"]],
        columns=["gen"],
        drop_first=True,
        dtype=float,
    )
    X_test = X_test.reindex(columns=X_train.columns, fill_value=0)
    X_train = X_train.astype(float)
    X_test = X_test.astype(float)

    # Fit proportional-odds ordinal logistic regression.
    ordinal_model = OrderedModel(y_train, X_train, distr="logit")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fitted = ordinal_model.fit(method="bfgs", maxiter=2000, disp=False)
        for warning in caught:
            print("Model warning:", str(warning.message))

    print("\nORDINAL LOGISTIC REGRESSION SUMMARY\n")
    print(fitted.summary())

    # Predict probability of each ordered OIV category.
    probabilities = np.asarray(fitted.model.predict(fitted.params, exog=X_test))
    if probabilities.ndim != 2 or probabilities.shape[1] != len(OIV_SCORES):
        raise RuntimeError(
            "Unexpected probability output shape: "
            f"{probabilities.shape}"
        )

    # Use expected OIV score for regression metrics.
    expected_scores = probabilities @ np.asarray(OIV_SCORES)
    # For score-category agreement, choose the category with highest probability.
    predicted_categories = np.asarray(OIV_SCORES)[
        probabilities.argmax(axis=1)
    ]
    actual = test["oiv"].to_numpy(dtype=int)

    mae = mean_absolute_error(actual, expected_scores)
    rmse = np.sqrt(mean_squared_error(actual, expected_scores))
    r2 = r2_score(actual, expected_scores)
    exact = 100 * np.mean(predicted_categories == actual)
    within_one = 100 * np.mean(np.abs(predicted_categories - actual) <= 2)

    metrics = pd.DataFrame([{
        "Model": "Ordinal Logistic Regression",
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "Exact OIV agreement (%)": exact,
        "Within one OIV category (%)": within_one,
    }])

    OUTPUT_DIR.mkdir(exist_ok=True)
    metrics.to_csv(OUTPUT_DIR / "ordinal_model_metrics.csv", index=False)

    prediction_table = pd.DataFrame({
        "actual_oiv": actual,
        "expected_predicted_oiv": expected_scores,
        "most_likely_oiv_category": predicted_categories,
    })
    for i, score in enumerate(OIV_SCORES):
        prediction_table[f"probability_oiv_{score}"] = probabilities[:, i]
    prediction_table.to_csv(
        OUTPUT_DIR / "ordinal_test_predictions.csv", index=False
    )

    # Plot 1: actual versus expected predicted score.
    plt.figure(figsize=(6, 6))
    plt.scatter(actual, expected_scores, alpha=0.75)
    plt.plot([1, 9], [1, 9], "--", label="Ideal prediction")
    plt.xlabel("Actual OIV score")
    plt.ylabel("Expected predicted OIV score")
    plt.title("Ordinal Logistic Regression: Actual vs Predicted")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "ordinal_actual_vs_predicted.png", dpi=200)
    plt.close()

    # Plot 2: category confusion matrix based on most likely category.
    matrix = confusion_matrix(
        actual, predicted_categories, labels=OIV_SCORES
    )
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=OIV_SCORES,
        yticklabels=OIV_SCORES,
    )
    plt.xlabel("Predicted OIV category")
    plt.ylabel("Actual OIV category")
    plt.title("Ordinal Logistic Regression: OIV Category Agreement")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "ordinal_confusion_matrix.png", dpi=200)
    plt.close()

    # Plot 3: average predicted category probabilities.
    mean_prob = probabilities.mean(axis=0)
    plt.figure(figsize=(7, 5))
    sns.barplot(x=OIV_SCORES, y=mean_prob)
    plt.xlabel("OIV category")
    plt.ylabel("Mean predicted probability")
    plt.title("Average Predicted Probability by OIV Category")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "ordinal_mean_probabilities.png", dpi=200)
    plt.close()

    print("\nORDINAL MODEL RESULTS\n")
    print(metrics.round(3).to_string(index=False))
    print(f"\nOutputs saved in: {OUTPUT_DIR.resolve()}")
    print(
        "\nInterpretation note: ordinal logistic regression respects the "
        "ordering of OIV categories. Results are from one grouped holdout "
        "split and should not be described as validation on unseen genotypes."
    )


if __name__ == "__main__":
    main()
