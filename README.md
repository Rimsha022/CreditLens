# CreditLens: Explainable Credit Scoring and Loan Approval Engine

## Project Overview

CreditLens is an end-to-end explainable machine learning system designed to assess credit risk and support loan approval decisions. It integrates over 58 million financial records to evaluate more than 307,000 labelled loan applications using SQL-based feature engineering, traditional credit scorecards, gradient boosting models and SHAP explainability.

The project goes beyond risk prediction by converting estimated repayment-difficulty probabilities into credit scores, risk grades and profit-based approval recommendations.

### Key Highlights

- Processed 58M+ financial records using SQL and SQLite.
- Benchmarked Logistic Regression, a Weight-of-Evidence (WoE) scorecard, LightGBM and XGBoost.
- Achieved a test ROC-AUC of 0.784 using LightGBM.
- Reduced the observed payment-difficulty rate among approved applicants from 8.07% to 4.48% at 80% approval in a held-out test simulation (44.5% relative reduction).
- Selected LightGBM for its near-equivalent predictive performance and approximately 3x faster training compared with XGBoost on the same laptop.
- Implemented SHAP explanations, fairness evaluation, probability calibration assessment and profit-based loan approval.

## Technology Stack

| Component | Tools |
|---|---|
| Programming and querying | Python, SQL |
| Database | SQLite |
| Data processing | pandas, NumPy |
| Machine learning | scikit-learn, LightGBM, XGBoost |
| Explainability | SHAP |
| Visualization | Matplotlib |
| Development | Jupyter Notebooks |

## Project Workflow

```text
Raw financial records
        ↓
SQLite data integration
        ↓
Exploratory data analysis
        ↓
SQL feature engineering
        ↓
Traditional scorecard and ML models
        ↓
Model evaluation and calibration
        ↓
SHAP explanations and fairness checks
        ↓
Risk grading and loan approval recommendations
```

## Problem Statement

A lender wants to know, on the day of an application:

1. How likely is this applicant to have payment difficulties?
2. Why?
3. Should the loan be approved?

The target is `TARGET = 1`, meaning payment difficulty on early instalments. This project calls it **default risk**. It is a proxy (a stand-in) for real default, not a confirmed loss.

## Dataset

**Dataset:** [Home Credit Default Risk – Kaggle](https://www.kaggle.com/competitions/home-credit-default-risk/data)

The original dataset and generated SQLite database are not included in this repository. Download the data directly from Kaggle to reproduce the project, subject to the competition rules and data-sharing restrictions.

| File | Rows | One row is |
|---|---|---|
| application_train.csv | 307,511 | Application with TARGET |
| application_test.csv | 48,744 | Application without TARGET (used to check population shift) |
| bureau.csv | 1,716,428 | Loan at another lender |
| bureau_balance.csv | 27,299,925 | Monthly status of an outside loan |
| previous_application.csv | 1,670,214 | Earlier Home Credit application |
| installments_payments.csv | 13,605,401 | Instalment payment |
| POS_CASH_balance.csv | 10,001,358 | Monthly shop or cash loan record |
| credit_card_balance.csv | 3,840,312 | Monthly card record |

`HomeCredit_columns_description.csv` explains the columns. The 7 files without `application_test` hold 58,441,149 rows. Only 8.1% of applicants had payment difficulty.

## Notebook Guide

| Notebook | What it does |
|---|---|
| [01_load_data](notebooks/01_load_data.ipynb) | Loads the CSV files into SQLite in chunks, adds indexes, checks row counts |
| [02_explore](notebooks/02_explore.ipynb) | Target balance, missing values, differences between groups |
| [03_features](notebooks/03_features.ipynb) | Builds features in SQL, one row per applicant, runs leakage checks, splits 70/15/15 |
| [04_scorecard](notebooks/04_scorecard.ipynb) | Logistic regression, and a points scorecard using WoE and Information Value |
| [05_boosting_models](notebooks/05_boosting_models.ipynb) | LightGBM and XGBoost, tuning, calibration, model choice, final test results |
| [06_explain_fairness](notebooks/06_explain_fairness.ipynb) | SHAP explanations, reason codes, gender and age check, population shift |
| [07_business_decision](notebooks/07_business_decision.ipynb) | Risk grades, approval cut-off, expected loss, applicant report |

### Data Leakage Prevention

Leakage means the model sees information that would not be known on the application day.

- All history is dated before the application (checked with SQL).
- 17 bureau rows that were updated after the application are left out.
- `SK_ID_CURR` and `TARGET` are never inputs. Gender is never an input.
- Bins, fill values and scaling are learned on train only.
- Train fits the models, validation chooses them, and test is used for final results only.

## Model Evaluation and Results

Test split: 46,127 applicants the models never learned from.

| Model | AUC | Gini | KS | PR-AUC | Defaulters in riskiest 10% | Default rate at 80% approval | Calibration error |
|---|---|---|---|---|---|---|---|
| Logistic regression, application only | 0.739 | 0.478 | 0.357 | 0.219 | 31.2% | 5.14% | 0.0021 |
| Logistic regression, all tables | 0.756 | 0.513 | 0.388 | 0.242 | 33.8% | 4.84% | 0.0029 |
| Scorecard (14 features) | 0.740 | 0.481 | 0.359 | 0.213 | 30.9% | 5.16% | 0.0017 |
| LightGBM, application only | 0.769 | 0.538 | 0.408 | 0.254 | 34.3% | 4.68% | 0.0047 |
| **LightGBM, all tables (final model)** | **0.784** | **0.567** | **0.436** | **0.277** | **36.6%** | **4.48%** | **0.0056** |
| XGBoost, application only | 0.768 | 0.535 | 0.405 | 0.250 | 33.9% | 4.70% | 0.0042 |
| XGBoost, all tables | 0.784 | 0.569 | 0.436 | 0.278 | 36.6% | 4.43% | 0.0042 |

Approving everyone in the test simulation gives an 8.07% observed payment-difficulty rate. Throughout the results, "default" refers to this target proxy, not confirmed financial default.

**What the measures mean**

- **AUC:** chance that a random defaulter gets a higher risk than a random non-defaulter. 0.5 is guessing.
- **Gini:** 2 × AUC − 1.
- **KS:** largest gap between the share of defaulters caught and the share of good clients flagged.
- **PR-AUC:** area under the precision-recall curve, useful for evaluating the minority risk class.
- **Calibration error:** average gap between predicted and actual default rate over 10 groups.

**Why LightGBM?** The model was chosen on validation, before test was opened. LightGBM (AUC 0.7816) and XGBoost (0.7822) were a near tie. XGBoost was very slightly better on AUC, PR-AUC and calibration, but LightGBM trained about 3 times faster (24 against 74 seconds on the laptop used). XGBoost is also very slightly ahead on test.

**Targets from the project plan** (final model, test): AUC ≥ 0.78 (0.784), Gini ≥ 0.56 (0.567), riskiest 10% holds ≥ 36% of defaulters (36.6%), calibration error ≤ 0.01 (0.0056). All are met, some by a small margin.

**Stability:** 5-fold cross-validation on train gives a mean AUC of 0.778 (standard deviation 0.0035).

## Model Performance Visualizations

![Model comparison](outputs/charts/12_model_comparison.png)

![Calibration on test](outputs/charts/13_calibration_test.png)

## Explainable AI (SHAP)

**SHAP** shows how much each feature pushed a prediction up or down. The three external scores matter most. History features from the SQL work carry about 28% of the total SHAP size.

![Most important features](outputs/charts/14_shap_importance.png)

The applicant report includes up to three reason codes highlighting factors that increase predicted risk. SHAP explains model predictions; it does not establish causal relationships.

## Business Decision and Credit Risk Assessment

Assumptions: margin of 10% on a repaid loan, and 60% of the loan lost on a default (LGD). Amounts have no stated currency, so **all profit figures are illustrative**.

### Expected Loss

`Expected Loss = PD × LGD × EAD`

- **PD:** predicted probability of payment difficulty (default proxy).
- **LGD:** assumed loss given default (60%).
- **EAD:** exposure at default, approximated by the loan amount.

### Approval Policy

**Rule: recommend approval when the predicted default risk is below 15.0%.** This cut-off gave the highest simulated profit on validation. The theoretical break-even threshold is margin ÷ (margin + LGD) = 14.3%.

| On the test split | Value |
|---|---|
| Approval rate | 85.9% |
| Default rate among approved | 5.1% (8.1% if everyone is approved) |
| Default rate among rejected | 26.1% |
| Share of all defaulters rejected | 45.5% |
| Simulated profit with the model | 1,600 million |
| Simulated profit approving everyone | 1,329 million |
| Additional simulated profit | 271 million |
| Expected loss / simulated realized loss of approved loans under assumed LGD | 703.8 / 703.3 million |

These amounts are in unspecified dataset units, not a stated currency. Simulated realized loss uses observed payment-difficulty labels and the assumed LGD; it is not an observed financial loss.

![Profit curve](outputs/charts/20_profit_curve.png)

### Risk Grades (Test Split)

| Grade | Predicted risk | Share of applicants | Actual default rate |
|---|---|---|---|
| A | under 3% | 31.8% | 1.6% |
| B | 3 to 6% | 27.5% | 4.2% |
| C | 6 to 10% | 16.7% | 8.2% |
| D | 10 to 20% | 15.2% | 15.0% |
| E | over 20% | 8.8% | 31.0% |

**Sensitivity:** across margins of 5 to 15% and LGD of 40 to 80%, the best cut-off ranges from 5.0% to 27.5% and approval from 52% to 95%. In all 9 simulated scenarios the model yields higher illustrative profit than approving everyone. The assumptions therefore matter a lot.

## Fairness and Population Stability

At the 15.0% cut-off on test:

| Group | Approval rate | Actual default rate | Missed-defaulter rate |
|---|---|---|---|
| Female | 88.5% | 7.0% | 59.9% |
| Male | 80.9% | 10.2% | 47.3% |
| Age 20 to 30 | 75.1% | 11.0% | 42.5% |
| Age 30 to 40 | 81.3% | 9.8% | 48.8% |
| Age 40 to 50 | 87.5% | 7.5% | 56.5% |
| Age 50 to 60 | 91.9% | 6.5% | 66.8% |
| Age 60 to 70 | 95.6% | 4.9% | 76.7% |

*Missed-defaulter rate* is the share of a group's defaulters who were approved.

The gaps are real and are reported as they are. Gender is not a model input, but other columns can be linked to it. **Age is a model input.** Whether this is acceptable is a legal and policy question that this project does not settle.

**Population shift:** the PSI (Population Stability Index, how different two score distributions are) between train applicants and `application_test` is 0.006. Below 0.1 is considered stable.

## Limitations

- Outcomes exist only for approved loans, so rejected applicants are not represented.
- There are no calendar dates, so performance over time is untested.
- The external scores (`EXT_SOURCE`) are strong, but their source is unknown.
- Margin and LGD are assumptions. This is not a regulatory model.
- Validation was used for early stopping, tuning, model choice and the cut-off, so validation numbers are slightly optimistic.
- A few bureau amounts are in other currencies and are added without conversion. Some outside debt amounts are negative and are kept as recorded.
- The scorecard uses numeric features only.
- Reason codes can include near-duplicate columns (such as age in days and in years) and age itself. A real lender would need rules for which reasons may be used.
- Check the Kaggle competition rules before publishing. Raw data, databases and saved applicant-level outputs must not be shared; review notebook outputs and charts before publication.

## How to Run Locally

### 1. Prerequisites

- Python 3.11
- Approximately 5 GB of free disk space
- At least 8 GB of RAM recommended
- Home Credit Default Risk dataset (downloaded separately)

### 2. Download the Dataset

Download the competition files from [Kaggle](https://www.kaggle.com/competitions/home-credit-default-risk/data) and extract the CSV files into the `home-credit-default-risk/` folder in the project root.

### 3. Create a Virtual Environment

Run the following command from the project root:

```bash
python -m venv .venv
```

**Windows (PowerShell):**

```powershell
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
source .venv/bin/activate
```

### 4. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 5. Run the Notebooks

Launch JupyterLab from the project root:

```bash
jupyter lab
```

Open the seven notebooks in `notebooks/` and run them in numerical order, from `01_load_data.ipynb` through `07_business_decision.ipynb`. Each notebook depends on the artifacts created by earlier notebooks.

Alternatively, in a shell that supports wildcard expansion, execute all notebooks with:

```bash
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks/*.ipynb
```

This command saves executed outputs in the notebooks. Do not commit applicant-level outputs after running them locally.

If LightGBM or XGBoost cannot be imported on macOS, users with Conda can try `conda install -c conda-forge lightgbm xgboost`.

## Project Structure

```
Credit_Risk/
├── README.md
├── requirements.txt
├── .gitignore
├── home-credit-default-risk/   data: the original CSV files only (not shared)
├── notebooks/                  01 to 07
├── database/                   credit_risk.db (created by the notebooks, not shared)
├── outputs/
│   ├── charts/                 reviewed aggregate charts
│   ├── tables/                 generated result tables (local only)
│   ├── models/                 saved models (not shared)
│   └── interview_notes.md       personal notes (local only)
└── docs/                       project plan and brief
```

## Data Privacy and Responsible Use

Use `.gitignore` to exclude the dataset, SQLite database, saved models, generated tables and credentials from version control. Before publishing, remove individual applicant records from saved notebook outputs and verify that shared charts contain only permitted aggregate information. Follow the Kaggle competition rules.

CreditLens is an educational portfolio project and a credit risk decision-support prototype. It is not a production-ready or regulatory-approved lending system. Real-world use would require additional validation, fairness assessment, policy review and human oversight.
