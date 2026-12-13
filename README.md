
# Grapevine Downy Mildew Resistance Prediction

**Project Code:** 19BIO112

## 1. Project Overview

Grapevine downy mildew, caused by the oomycete *Plasmopara viticola*, is a major disease affecting grapevine cultivation.

This project explores machine learning approaches for predicting grapevine downy mildew resistance using phenotypic observations and the OIV 452-1 resistance scoring system.

The OIV scale contains five ordered resistance categories:

| OIV Score | Resistance Level |
|---|---|
| 1 | Very low resistance |
| 3 | Low resistance |
| 5 | Medium resistance |
| 7 | High resistance |
| 9 | Very high resistance |

The project implements and compares three models:

1. Decision Tree Regressor
2. Random Forest Regressor
3. Ordinal Logistic Regression (Cumulative Logit Model)

The objective is to evaluate how different machine learning approaches predict observed resistance scores and whether an ordinal model better represents the ordered nature of the OIV scale.

## 2. Dataset

The project uses the grapevine phenotyping dataset from:

- Hugging Face repository: https://huggingface.co/treizh/oiv_ld_phenotyping
- Dataset file: `phenotype_differenciation_dataset.csv`

The dataset contains phenotypic observations from grapevine leaf-disc experiments.

### Features used

| Feature | Description |
|---|---|
| `gen` | Grapevine genotype |
| `dpi` | Days post-inoculation |
| `oiv` | Observed OIV resistance score (target) |

Additional columns are used to identify experimental and leaf-disc groups.

The `p_oiv` column is intentionally excluded because it represents an existing predicted score rather than the observed target.

### Target variable

The target is the observed OIV resistance score, restricted to the five categories:

`1, 3, 5, 7, 9`

The dataset is cleaned by removing incomplete observations and invalid target scores.

## 3. Methodology

### 3.1 Data preprocessing

The preprocessing workflow includes:

- Loading the semicolon-separated CSV dataset.
- Checking required columns.
- Converting observation days and OIV scores to numeric values.
- Removing incomplete observations.
- Retaining valid OIV categories.
- Grouping repeated observations from the same leaf-disc experimental unit.

### 3.2 Train-test splitting

A grouped holdout split is implemented using `GroupShuffleSplit`.

- Test proportion: 20%
- Random state: 42
- Repeated observations from the same leaf-disc group are kept together.

This reduces leakage caused by repeated measurements of the same experimental unit.

**Limitation:** Different observations of the same grapevine genotype may still occur in both training and testing sets. Therefore, the results should not be interpreted as validation on completely unseen genotypes.

## 4. Models Implemented

### Model 1: Decision Tree Regressor

A Decision Tree Regressor predicts the OIV score by recursively splitting the feature space.

Configuration:

- Maximum depth: 3
- Minimum samples per leaf: 4
- Random state: 42

### Model 2: Random Forest Regressor

Random Forest combines multiple decision trees to reduce prediction variance through ensemble learning.

Configuration:

- Number of estimators: 200
- Maximum depth: 4
- Minimum samples per leaf: 3
- Random state: 42

### Model 3: Ordinal Logistic Regression

An Ordinal Logistic Regression model using the cumulative logit (proportional-odds) formulation is implemented using `statsmodels`.

Unlike ordinary regression, this model explicitly considers the ordered categories of the OIV resistance scale.

It estimates probabilities for the five ordered resistance categories.

The expected OIV score is calculated from the predicted category probabilities.

The most probable category is also extracted for classification-style evaluation.

## 5. Model Evaluation

The models are evaluated using:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- Coefficient of Determination (R²)
- Exact OIV category agreement
- Agreement within one OIV category

For the tree-based regressors, continuous predictions are rounded to the nearest valid OIV category for category-agreement calculations.

For Ordinal Logistic Regression, the most probable OIV category is used for category-agreement calculations, while expected scores are used for MAE, RMSE and R².

### Final experimental results

Results from the saved grouped holdout test set (115 observations):

| Model | MAE | RMSE | R² | Exact Agreement |
|---|---:|---:|---:|---:|
| Decision Tree | 0.910 | 1.440 | 0.546 | 59.13% |
| Random Forest | 0.776 | 1.227 | 0.670 | 60.00% |
| Ordinal Logistic | 0.748 | 1.138 | 0.716 | 64.35% |

Ordinal Logistic Regression achieved the best MAE, RMSE, R² and exact category agreement in this experiment.

Random Forest achieved the highest agreement within one OIV category:

- Decision Tree: 95.65%
- Random Forest: 97.39%
- Ordinal Logistic Regression: 93.91%

These results are from one grouped holdout split and should not be interpreted as results from repeated cross-validation.

## 6. Project Structure

```text
grapevine_downy_mildew_project_19BIO112/
│
├── README.md
├── requirements.txt
├── grapevine_resistance.py
├── grapevine_ordinal_model.py
├── phenotype_differenciation_dataset.csv
│
├── outputs/
│   ├── 01_score_distribution.png
│   ├── 02_scores_by_genotype.png
│   ├── 03_actual_vs_predicted_decision_tree.png
│   ├── 03_actual_vs_predicted_random_forest.png
│   ├── 04_score_matrix_decision_tree.png
│   ├── 04_score_matrix_random_forest.png
│   ├── 05_feature_importance.png
│   ├── 06_model_comparison.png
│   ├── model_comparison.csv
│   └── random_forest_feature_importance.csv
│
├── ordinal_outputs/
│   ├── ordinal_actual_vs_predicted.png
│   ├── ordinal_confusion_matrix.png
│   ├── ordinal_mean_probabilities.png
│   ├── ordinal_model_metrics.csv
│   └── ordinal_test_predictions.csv
│
└── literature/
    ├── Literature Review - Phenotyping Grapevine Resistance to Downy Mildew.pdf
    ├── Phenotyping Grapevine Resistance to Downy Mildew.pptx
    └── Project Report - Phenotyping Grapevine Resistance to Downy Mildew.pdf
```

## 7. Installation

Requirements:

- Python 3.9 or later
- pandas
- numpy
- matplotlib
- seaborn
- scikit-learn
- statsmodels

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Place `phenotype_differenciation_dataset.csv` in the project root directory alongside the Python scripts.

## 8. Execution

Run the baseline models:

```bash
python grapevine_resistance.py
```

Run the ordinal model:

```bash
python grapevine_ordinal_model.py
```

The scripts generate their respective figures, prediction files and evaluation metrics in the `outputs` and `ordinal_outputs` directories.

## 9. Interpretation and Limitations

The results indicate that the ordinal logistic model performed best on the selected grouped holdout test set for MAE, RMSE, R² and exact OIV agreement.

Random Forest achieved the highest agreement within one OIV category.

However, several limitations must be considered:

- The evaluation uses one grouped train-test split.
- The dataset contains repeated phenotypic observations.
- Genotypes can occur in both training and test sets.
- The predictors are genotype identity and days post-inoculation, not DNA sequence variants.
- The models predict observed phenotypic OIV scores and do not establish causal genetic relationships.
- Performance on completely unseen grapevine genotypes has not been established.

The project demonstrates a comparative machine learning workflow for phenotypic resistance-score prediction, with particular attention to the ordered structure of the OIV scoring system.

## 10. Conclusion

Three machine learning approaches were implemented and evaluated for grapevine downy mildew resistance-score prediction.

The Decision Tree and Random Forest models provide continuous regression-based predictions, whereas Ordinal Logistic Regression explicitly models the ordered resistance categories.

In the current experiment, Ordinal Logistic Regression achieved the strongest overall results on MAE, RMSE, R² and exact OIV agreement. Random Forest performed best for agreement within one OIV category.

Further validation across independent experiments and unseen grapevine genotypes is required before practical deployment.
