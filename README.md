# House Price Prediction Using Machine Learning

![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python&logoColor=white)
![scikit--learn](https://img.shields.io/badge/scikit--learn-ML%20Pipeline-F7931E?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-enabled-brightgreen)
![LightGBM](https://img.shields.io/badge/LightGBM-enabled-9cf)

A complete regression workflow that predicts median house values for California districts from 1990 census block-group data — exploratory analysis and a preprocessing pipeline, baseline and cross-validated model comparison, hyperparameter tuning, residual diagnostics, and a reusable prediction function, plus an extended experiment comparing gradient-boosting libraries with engineered features.

## Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Project Workflow](#project-workflow)
- [Results](#results)
- [Using the Trained Model](#using-the-trained-model)
- [Tech Stack](#tech-stack)
- [Getting Started](#getting-started)
- [Project Structure](#project-structure)
- [Future Improvements](#future-improvements)

## Overview

This notebook builds an end-to-end machine learning pipeline to predict `median_house_value` for California housing districts. It covers:

- Exploratory data analysis (distributions, correlations, outliers)
- A `scikit-learn` preprocessing pipeline (imputation, scaling, one-hot encoding)
- A linear regression baseline
- A 5-model comparison (Linear Regression, Ridge, Lasso, Random Forest, HistGradientBoosting) via 5-fold cross-validation
- Hyperparameter tuning of the best-performing model with `GridSearchCV`
- Residual analysis on the final tuned model
- A `predict_house_price()` function for single-record inference
- An extended experiment with engineered features, a log-transformed target, and a head-to-head comparison of HistGradientBoosting, XGBoost, and LightGBM

## Dataset

The notebook loads a local `housing.csv` — the classic California housing dataset derived from the 1990 U.S. census (one row per census block group). It is **not included in this repository**; supply your own copy (e.g., from Kaggle's "California Housing Prices" dataset) and point `CSV_PATH` to it.

**Shape:** 20,640 rows × 10 columns

| Feature | Type | Description |
|---|---|---|
| `longitude` | float | Geographic longitude of the block group |
| `latitude` | float | Geographic latitude of the block group |
| `housing_median_age` | float | Median age of houses in the block group (years) |
| `total_rooms` | float | Total rooms across all households in the block group |
| `total_bedrooms` | float | Total bedrooms across all households (207 missing values) |
| `population` | float | Total population in the block group |
| `households` | float | Total number of households in the block group |
| `median_income` | float | Median household income, in tens of thousands of USD |
| `ocean_proximity` | categorical | Location relative to the ocean (5 classes) |
| `median_house_value` | float — **target** | Median house value in USD |

`ocean_proximity` distribution: `<1H OCEAN` (9,136), `INLAND` (6,551), `NEAR OCEAN` (2,658), `NEAR BAY` (2,290), `ISLAND` (5) — the `ISLAND` class is extremely rare.

**Data quality notes:**
- No duplicate rows.
- Only `total_bedrooms` has missing values (207 rows, ~1%).
- `median_house_value` is capped at $500,001 — 965 rows (~4.7% of the data) share this exact value, which can distort predictions for high-value districts.
- `median_income` is by far the strongest single predictor of the target (Pearson correlation ≈ 0.688); `latitude` (-0.144) and `longitude` (-0.046) are weakly negatively correlated with it.

## Project Workflow

1. **EDA** — shape/info checks, missing-value and duplicate audits, descriptive statistics, count plots for `ocean_proximity`, histograms and box plots for every numeric feature, and a correlation heatmap.
2. **Preprocessing pipeline** — an 80/20 train/test split (16,512 train / 4,128 test rows, `random_state=42`) feeding a `ColumnTransformer`: numeric features get median imputation + standard scaling, `ocean_proximity` gets most-frequent imputation + one-hot encoding.
3. **Baseline model** — a `LinearRegression` on the full pipeline, evaluated on train and test.
4. **Model comparison** — `LinearRegression`, `Ridge`, `Lasso`, `RandomForestRegressor`, and `HistGradientBoostingRegressor`, each scored with 5-fold cross-validation on RMSE, MAE, and R².
5. **Hyperparameter tuning** — `GridSearchCV` over 243 parameter combinations (1,215 fits) for `HistGradientBoostingRegressor`, the best CV performer.
6. **Final evaluation** — the tuned model refit on the full training set and scored on the held-out test set.
7. **Residual analysis** — residuals-vs-predictions scatter plot and residual distribution histogram.
8. **Predictive system** — `predict_house_price()`, a function that wraps the tuned pipeline for single-record inference.
9. **Extended experiment** — ratio features (`rooms_per_household`, `bedrooms_per_room`, `population_per_household`), a log1p-transformed target, exploratory spatial clustering with `KMeans`/`GroupKFold`, and a re-tuned `HistGradientBoostingRegressor` compared against `XGBoost` and `LightGBM`.

## Results

### Baseline: Linear Regression

| Split | RMSE | MAE | R² |
|---|---|---|---|
| Train | $68,433.94 | $49,594.84 | 0.650 |
| Test | $70,059.19 | $50,670.49 | 0.625 |

### 5-Fold Cross-Validation Model Comparison

| Model | CV RMSE | CV MAE | CV R² |
|---|---|---|---|
| **HistGradientBoosting** | **$48,277.37** | **$32,353.19** | **0.826** |
| Random Forest | $49,445.29 | $32,328.53 | 0.817 |
| Ridge | $68,595.62 | $49,664.33 | 0.648 |
| Lasso | $68,603.23 | $49,667.26 | 0.648 |
| Linear Regression | $68,604.16 | $49,667.16 | 0.648 |

`HistGradientBoostingRegressor` was the strongest performer and was carried forward for tuning.

### Tuned Final Model

`GridSearchCV` best CV RMSE: **$47,408.38**, with best parameters:

| Parameter | Value |
|---|---|
| `learning_rate` | 0.1 |
| `max_depth` | None |
| `max_leaf_nodes` | 63 |
| `min_samples_leaf` | 20 |
| `l2_regularization` | 0.1 |

Refit on the full training set:

| Split | RMSE | MAE | R² |
|---|---|---|---|
| Train | $36,086.48 | $24,537.34 | 0.903 |
| Test | $46,931.20 | $31,156.24 | 0.832 |

The gap between train and test performance suggests some overfitting, though a test R² of 0.832 is a solid result for this dataset.

### Extended Experiment: Boosting Library Comparison

Using engineered ratio features and a log-transformed target (predictions converted back to dollars for comparison):

| Model | RMSE | R² |
|---|---|---|
| **HistGradientBoosting** (re-tuned: `max_bins=128`, `max_iter=300`) | **$46,904.69** | **0.8321** |
| LightGBM | $48,733.04 | 0.8188 |
| XGBoost | $49,270.48 | 0.8147 |

This experiment used a plain random train/test split — the `KMeans`/`GroupKFold` spatial grouping set up earlier in this section wasn't yet wired into the evaluation (see [Future Improvements](#future-improvements)). This phase also drops `ocean_proximity` and skips the earlier imputation/scaling pipeline, relying instead on the tree models' native handling of missing values.

## Using the Trained Model

The tuned pipeline (`hgb_best`, from the main workflow) is wrapped for single-record predictions:

```python
def predict_house_price(
    model,
    longitude: float,
    latitude: float,
    housing_median_age: float,
    total_rooms: float,
    total_bedrooms: float,
    population: float,
    households: float,
    median_income: float,
    ocean_proximity: str
) -> float:
    """
    Predict median_house_value for one new house.
    total_bedrooms can be np.nan (pipeline will impute).
    """
    new_row = pd.DataFrame([{
        "longitude": longitude,
        "latitude": latitude,
        "housing_median_age": housing_median_age,
        "total_rooms": total_rooms,
        "total_bedrooms": total_bedrooms,
        "population": population,
        "households": households,
        "median_income": median_income,
        "ocean_proximity": ocean_proximity
    }])
    return float(model.predict(new_row)[0])
```

Example:

```python
example_pred = predict_house_price(
    model=hgb_best,
    longitude=-122.230,
    latitude=37.880,
    housing_median_age=41,
    total_rooms=880,
    total_bedrooms=129,
    population=322,
    households=126,
    median_income=8.3252,
    ocean_proximity="NEAR BAY"
)
# → 454174.85
```

This record's actual value in the dataset is $452,600 — the model's prediction lands within about $1,575 of the true value.

## Tech Stack

- **Python** 3.10
- **pandas** / **numpy** — data handling
- **matplotlib** / **seaborn** — visualization
- **scikit-learn** — pipelines, preprocessing, model selection, and the Linear/Ridge/Lasso/RandomForest/HistGradientBoosting models
- **XGBoost** and **LightGBM** — gradient boosting comparison in the extended experiment

## Getting Started

1. Install dependencies:
   ```bash
   pip install numpy pandas matplotlib seaborn scikit-learn xgboost lightgbm jupyter
   ```
2. Obtain `housing.csv` (the California housing dataset) and place it alongside the notebook, or update the `CSV_PATH` variable near the top of the notebook to point to your copy — it's currently hardcoded to a local path.
3. Launch Jupyter and run the cells in order:
   ```bash
   jupyter notebook HousePricePrediction.ipynb
   ```

## Project Structure

```
House-Price-Prediction/
├── HousePricePrediction.ipynb   # Main analysis & modeling notebook
├── housing.csv                  # Dataset — not included, add your own copy
└── README.md                    # This file
```

## Future Improvements

- Wire the `KMeans`/`GroupKFold` spatial grouping (already defined in the extended experiment) into the actual evaluation split, to test geographic generalization rather than a random split.
- Apply one consistent preprocessing pipeline across both modeling phases so every model sees the same features and encoding.
- Persist the final pipeline with `joblib` so predictions don't require retraining each session.
- Add a `requirements.txt` or environment file for reproducibility.
- Wrap `predict_house_price()` in a small API (FastAPI/Flask) or a Streamlit app for interactive use.
- Add automated tests around the preprocessing pipeline and prediction function.

---

*This README was generated from the contents of `HousePricePrediction.ipynb`. No license is currently specified — add a `LICENSE` file (e.g., MIT) if you plan to share or open-source this project.*
