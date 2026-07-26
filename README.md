# Loan Prediction Using Machine Learning

![Python](https://img.shields.io/badge/Python-3.13-blue?logo=python&logoColor=white)
![scikit--learn](https://img.shields.io/badge/scikit--learn-SVM-F7931E?logo=scikitlearn&logoColor=white)

A binary classification workflow that predicts loan approval status for applicants using a linear Support Vector Classifier — data cleaning, categorical encoding, exploratory visualizations, a stratified train/test split, and model evaluation.

## Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Project Workflow](#project-workflow)
- [Results](#results)
- [Tech Stack](#tech-stack)
- [Getting Started](#getting-started)
- [Project Structure](#project-structure)
- [Future Improvements](#future-improvements)

## Overview

This notebook builds a classification pipeline to predict `Loan_Status` (approved or not) for loan applicants, using the well-known "Loan Prediction" dataset originally from an Analytics Vidhya hackathon for Dream Housing Finance. It covers:

- Data cleaning (missing-value removal, categorical recoding)
- Exploratory visualizations (Education and Marital Status vs. loan approval)
- Categorical-to-numeric encoding
- A stratified 80/20 train/test split
- Training and evaluating a linear-kernel `SVC` (Support Vector Classifier)

## Dataset

The notebook loads a local CSV — `train_u6lujuX_CVtuZ9i.csv`, the classic "Loan Prediction" dataset. It is **not included in this repository**; supply your own copy and update the hardcoded file path in the notebook.

**Original shape:** 614 rows × 13 columns. **After dropping rows with missing values:** 480 rows.

| Column | Type | Description |
|---|---|---|
| `Loan_ID` | string | Unique loan application ID (dropped before modeling) |
| `Gender` | categorical | Male / Female |
| `Married` | categorical | Applicant's marital status (Yes/No) |
| `Dependents` | categorical | Number of dependents (0, 1, 2, `3+` recoded to `4`) |
| `Education` | categorical | Graduate / Not Graduate |
| `Self_Employed` | categorical | Yes/No |
| `ApplicantIncome` | numeric | Applicant's monthly income |
| `CoapplicantIncome` | numeric | Co-applicant's monthly income |
| `LoanAmount` | numeric | Loan amount requested, in thousands |
| `Loan_Amount_Term` | numeric | Loan repayment term, in months |
| `Credit_History` | numeric (0/1) | Whether credit history meets guidelines |
| `Property_Area` | categorical | Urban / Semiurban / Rural |
| `Loan_Status` | categorical — **target** | Loan approved: `Y` / `N` |

**Missing values (before cleaning):**

| Column | Missing |
|---|---|
| `Credit_History` | 50 |
| `Self_Employed` | 32 |
| `LoanAmount` | 22 |
| `Dependents` | 15 |
| `Loan_Amount_Term` | 14 |
| `Gender` | 13 |
| `Married` | 3 |

**Data quality notes:**
- 134 of 614 rows (~22%) contain at least one missing value and are dropped entirely rather than imputed, leaving 480 rows for modeling.
- `Dependents` values of `"3+"` are recoded to `4` so the column can be treated numerically (274 applicants have 0 dependents, 85 have 2, 80 have 1, and 41 have 4/`"3+"`).
- The intended `Loan_Status` → 0/1 mapping targets a column named `Loan_status` (lowercase `s`), which doesn't match the actual `Loan_Status` column — so it has no effect, and the target keeps its original `Y`/`N` string labels. This is harmless here since scikit-learn accepts string class labels directly for classification targets.

## Project Workflow

1. **Load data** — read the CSV into a DataFrame.
2. **Initial EDA** — `shape`, `describe()`, and a missing-value audit.
3. **Clean missing values** — drop every row with any missing value (614 → 480 rows).
4. **Recode `Dependents`** — `"3+"` → `4`.
5. **Visualize** — count plots of `Education` and `Married` against `Loan_Status`.
6. **Encode categoricals** — `Married`, `Gender`, `Self_Employed`, `Property_Area`, and `Education` mapped to numeric codes.
7. **Split features/target** — `X` drops `Loan_ID` and `Loan_Status`; `Y` is `Loan_Status`.
8. **Train/test split** — 80/20, stratified on `Y`, `random_state=2` (384 train / 96 test rows).
9. **Train model** — a linear-kernel `SVC`.
10. **Evaluate** — accuracy on both the training and test sets.

## Results

| Split | Accuracy |
|---|---|
| Train | 77.86% |
| Test | 81.25% |

Test accuracy comes out slightly higher than training accuracy here — plausible with a 96-row test set, but worth confirming with cross-validation rather than a single split. Accuracy is also the only metric reported; since it doesn't distinguish false approvals from false rejections, adding precision/recall/F1 or a confusion matrix (and checking class balance in `Loan_Status`) would give a fuller picture.

## Tech Stack

- **Python** 3.13
- **pandas** / **numpy** — data handling
- **matplotlib** / **seaborn** — visualization
- **scikit-learn** — `SVC`, `train_test_split`, `accuracy_score`

## Getting Started

1. Install dependencies:
   ```bash
   pip install numpy pandas matplotlib seaborn scikit-learn jupyter
   ```
2. Obtain the dataset (`train_u6lujuX_CVtuZ9i.csv`) and place it alongside the notebook, or update the hardcoded path near the top of the notebook.
3. Launch Jupyter and run the cells in order:
   ```bash
   jupyter notebook loan_pred.ipynb
   ```

## Project Structure

```
Loan-Prediction/
├── loan_pred.ipynb              # Main analysis & modeling notebook
├── train_u6lujuX_CVtuZ9i.csv    # Dataset — not included, add your own copy
└── README.md                    # This file
```

## Future Improvements

- Impute missing values (mode for categorical columns, median for numeric ones) instead of dropping ~22% of records.
- Scale numeric features (`ApplicantIncome`, `CoapplicantIncome`, `LoanAmount`) before training — SVMs are sensitive to feature magnitude, and these features span into the tens of thousands while others are 0/1.
- Fix the `Loan_status`/`Loan_Status` naming mismatch so the target is explicitly encoded to 0/1; harmless today, but needed for metrics like ROC-AUC that expect numeric labels.
- Report precision, recall, F1, and a confusion matrix alongside accuracy.
- Validate with cross-validation rather than a single train/test split.
- Compare against other classifiers (Logistic Regression, Random Forest, Gradient Boosting).
- Add a `requirements.txt` and persist the trained model with `joblib`.

---

 
