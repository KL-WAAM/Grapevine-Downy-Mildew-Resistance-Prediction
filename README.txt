# Grapevine Downy Mildew Resistance Prediction (19BIO112)

This package contains a Python implementation using exactly two machine-learning models:

1. Decision Tree Regressor
2. Random Forest Regressor

## Dataset

The script attempts to download the genotype differentiation dataset from:

https://huggingface.co/treizh/oiv_ld_phenotyping/resolve/main/data/genotype_differenciation_dataset.csv

Repository:
https://huggingface.co/treizh/oiv_ld_phenotyping

If automatic download fails:
1. Open https://huggingface.co/treizh/oiv_ld_phenotyping/tree/main/data
2. Download `genotype_differenciation_dataset.csv`
3. Place it in the same folder as `grapevine_resistance.py`

## Requirements

- Python 3.9 or later
- pandas
- numpy
- matplotlib
- seaborn
- scikit-learn

Install packages:

```bash
pip install -r requirements.txt
```

## Run

```bash
python grapevine_resistance.py
```

The program:
- loads the CSV,
- prints the dataset columns and sample rows,
- attempts to identify identifier, genotype, observation-day and OIV score columns,
- removes incomplete rows,
- plots target distribution and scores by genotype,
- splits data by leaf-disc identifier to reduce leakage from repeated observations,
- trains the two regressors,
- calculates MAE, RMSE, R2, exact OIV score agreement and agreement within one OIV category,
- saves tables and figures in the `outputs` folder.

## If column detection fails

The script prints all column names. Open `grapevine_resistance.py` and set these four values near the top to the exact column names printed by the script:

```python
ID_COL = "exact identifier column"
GENOTYPE_COL = "exact genotype column"
DPI_COL = "exact observation day column"
TARGET_COL = "exact OIV score column"
```

Run the script again.

## Important scientific limitation

The predictors in this implementation are genotype identity and days post-inoculation. The task is therefore prediction of observed OIV resistance scores for the genotypes represented in this dataset. It is not a DNA-marker model and does not establish prediction for unseen genotypes. The grouped split keeps observations from the same leaf-disc identifier together, but genotypes may still occur in both training and test sets.

The Decision Tree and Random Forest are established algorithms. The project contribution is their controlled comparison on this biological dataset, not invention of new algorithms.

## Outputs

The `outputs` directory contains:
- `01_score_distribution.png`
- `02_scores_by_genotype.png`
- `03_model_comparison.png`
- actual-vs-predicted figures for both models
- score agreement matrices for both models
- `model_comparison.csv`
- `random_forest_feature_importance.csv`

Use only the metrics produced by your own successful run in the report or presentation.
