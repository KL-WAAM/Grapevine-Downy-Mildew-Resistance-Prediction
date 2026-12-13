"""
19BIO112 - Grapevine Downy Mildew Resistance Prediction
Two models:
1. Decision Tree Regressor
2. Random Forest Regressor

Keep this file in the same folder as:
phenotype_differenciation_dataset.csv

Run:
    pip install pandas numpy matplotlib seaborn scikit-learn
    python grapevine_resistance.py
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    confusion_matrix
)

DATA_FILE = Path("phenotype_differenciation_dataset.csv")
OUTPUT_DIR = Path("outputs")
RANDOM_STATE = 42


def main():
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            "Dataset not found. Put phenotype_differenciation_dataset.csv "
            "in the same folder as grapevine_resistance.py."
        )

    # This repository CSV is semicolon-separated.
    df = pd.read_csv(DATA_FILE, sep=";")

    print("Raw dataset shape:", df.shape)
    print("Columns:", df.columns.tolist())
    print("\nFirst five rows:\n", df.head())

    required = [
        "experiment", "inoc", "gen", "cpm", "plaque",
        "file_name", "dpi", "col", "row", "oiv"
    ]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(
            f"Expected columns not found: {missing}\n"
            f"Columns present: {df.columns.tolist()}"
        )

    # oiv is the observed/manual OIV score.
    # p_oiv is excluded because it is an existing prediction.
    data = df[required].copy()
    data["dpi"] = pd.to_numeric(data["dpi"], errors="coerce")
    data["oiv"] = pd.to_numeric(data["oiv"], errors="coerce")
    data = data.dropna(
        subset=["gen", "dpi", "oiv", "experiment", "inoc", "cpm", "plaque"]
    ).copy()

    # OIV 452-1 score categories.
    data = data[data["oiv"].isin([1, 3, 5, 7, 9])].copy()
    if data.empty:
        raise ValueError(
            "No valid OIV scores (1, 3, 5, 7, 9) found. "
            "Check the dataset's oiv column."
        )

    # Keep repeated observations of the same disc together in the split.
    group_columns = ["experiment", "inoc", "gen", "cpm", "plaque"]
    data["disc_group"] = data[group_columns].astype(str).agg("|".join, axis=1)

    print("\nClean dataset shape:", data.shape)
    print("\nOIV score distribution:\n", data["oiv"].value_counts().sort_index())
    print("\nGenotype distribution:\n", data["gen"].value_counts())
    print("\nUnique disc groups:", data["disc_group"].nunique())

    OUTPUT_DIR.mkdir(exist_ok=True)

    # Figure 1: target distribution.
    plt.figure(figsize=(7, 5))
    sns.countplot(data=data, x="oiv", order=[1, 3, 5, 7, 9])
    plt.title("Distribution of Observed Downy Mildew Resistance Scores")
    plt.xlabel("Observed OIV resistance score")
    plt.ylabel("Number of observations")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "01_score_distribution.png", dpi=200)
    plt.close()

    # Figure 2: scores across genotypes.
    plt.figure(figsize=(9, 5))
    sns.boxplot(data=data, x="gen", y="oiv")
    plt.title("Observed Resistance Scores Across Grapevine Genotypes")
    plt.xlabel("Genotype")
    plt.ylabel("Observed OIV score")
    plt.xticks(rotation=40, ha="right")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "02_scores_by_genotype.png", dpi=200)
    plt.close()

    # Predict observed OIV score from genotype and day.
    # Note: this evaluates represented genotypes, not unseen genotypes.
    X = data[["gen", "dpi"]]
    y = data["oiv"]
    groups = data["disc_group"]

    splitter = GroupShuffleSplit(
        n_splits=1, test_size=0.20, random_state=RANDOM_STATE
    )
    train_idx, test_idx = next(splitter.split(X, y, groups=groups))

    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    overlap = (
        set(groups.iloc[train_idx])
        .intersection(set(groups.iloc[test_idx]))
    )
    print("\nTraining observations:", len(X_train))
    print("Testing observations:", len(X_test))
    print("Overlapping disc groups:", len(overlap))
    if overlap:
        raise RuntimeError("Data leakage: a disc group occurs in both splits.")

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "genotype",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("encoder", OneHotEncoder(handle_unknown="ignore"))
                ]),
                ["gen"]
            ),
            (
                "dpi",
                SimpleImputer(strategy="median"),
                ["dpi"]
            )
        ]
    )

    # Exactly two models.
    models = {
        "Decision Tree Regressor": DecisionTreeRegressor(
            max_depth=3,
            min_samples_leaf=4,
            random_state=RANDOM_STATE
        ),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=200,
            max_depth=4,
            min_samples_leaf=3,
            random_state=RANDOM_STATE
        )
    }

    valid_scores = np.array([1, 3, 5, 7, 9])
    results = []

    for model_name, estimator in models.items():
        pipeline = Pipeline([
            ("preprocessing", preprocessor),
            ("model", estimator)
        ])
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)

        # Round continuous predictions to the nearest valid OIV score.
        rounded_predictions = valid_scores[
            np.abs(predictions[:, None] - valid_scores[None, :]).argmin(axis=1)
        ]
        actual = y_test.to_numpy()

        results.append({
            "Model": model_name,
            "MAE": mean_absolute_error(y_test, predictions),
            "RMSE": np.sqrt(mean_squared_error(y_test, predictions)),
            "R2": r2_score(y_test, predictions),
            "Exact OIV agreement (%)": 100 * np.mean(
                rounded_predictions == actual
            ),
            "Within one OIV category (%)": 100 * np.mean(
                np.abs(rounded_predictions - actual) <= 2
            )
        })

        tag = (
            "decision_tree"
            if model_name.startswith("Decision Tree")
            else "random_forest"
        )

        # Actual vs predicted plot.
        plt.figure(figsize=(6, 6))
        plt.scatter(y_test, predictions, alpha=0.75)
        plt.plot([1, 9], [1, 9], "--", label="Ideal prediction")
        plt.xlabel("Actual OIV score")
        plt.ylabel("Predicted OIV score")
        plt.title(f"Actual vs Predicted: {model_name}")
        plt.legend()
        plt.tight_layout()
        plt.savefig(
            OUTPUT_DIR / f"03_actual_vs_predicted_{tag}.png", dpi=200
        )
        plt.close()

        # Confusion-style matrix for rounded ordinal scores.
        matrix = confusion_matrix(
            actual, rounded_predictions, labels=valid_scores
        )
        plt.figure(figsize=(6, 5))
        sns.heatmap(
            matrix,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=valid_scores,
            yticklabels=valid_scores
        )
        plt.xlabel("Predicted OIV score")
        plt.ylabel("Actual OIV score")
        plt.title(f"OIV Score Agreement: {model_name}")
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / f"04_score_matrix_{tag}.png", dpi=200)
        plt.close()

        # Random Forest feature importance.
        if tag == "random_forest":
            feature_names = (
                pipeline.named_steps["preprocessing"].get_feature_names_out()
            )
            importances = pipeline.named_steps["model"].feature_importances_
            importance_df = pd.DataFrame({
                "Feature": feature_names,
                "Importance": importances
            }).sort_values("Importance", ascending=False)

            importance_df.to_csv(
                OUTPUT_DIR / "random_forest_feature_importance.csv",
                index=False
            )

            plt.figure(figsize=(8, 5))
            sns.barplot(
                data=importance_df,
                x="Importance",
                y="Feature"
            )
            plt.title("Random Forest Feature Importance")
            plt.tight_layout()
            plt.savefig(OUTPUT_DIR / "05_feature_importance.png", dpi=200)
            plt.close()

    results_df = pd.DataFrame(results)
    print("\nMODEL COMPARISON\n")
    print(results_df.round(3).to_string(index=False))
    results_df.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)

    results_df.set_index("Model")[["MAE", "RMSE"]].plot(
        kind="bar", figsize=(8, 5)
    )
    plt.title("Decision Tree vs Random Forest")
    plt.ylabel("Error (lower is better)")
    plt.xticks(rotation=10)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "06_model_comparison.png", dpi=200)
    plt.close()

    print(f"\nCompleted. Results saved in: {OUTPUT_DIR.resolve()}")
    print("Use only the metrics generated by your run in your report.")


if __name__ == "__main__":
    main()
