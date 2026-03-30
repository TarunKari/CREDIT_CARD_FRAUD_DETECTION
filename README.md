# Credit Card Fraud Detection
## CSEMDSME01 – Model Engineering | Task 1

A complete machine learning project for detecting fraudulent credit card transactions
using Logistic Regression and Random Forest inside scikit-learn pipelines, with both
Exhaustive Grid Search and Randomized Search hyperparameter optimisation.

---

## Project Structure

```
fraud_detection/
├── config/
│   └── config.py                   # ALL constants, paths, param grids
├── src/
│   ├── data/
│   │   ├── loader.py               # Load CSV or generate synthetic data
│   │   └── preprocessor.py         # Stratified split, EDA summary
│   ├── models/
│   │   ├── logistic_regression.py  # LR pipeline builder
│   │   ├── random_forest.py        # RF pipeline + feature importance
│   │   └── model_factory.py        # Unified registry
│   ├── evaluation/
│   │   └── evaluator.py            # CV, GridSearch, RandomizedSearch,
│   │                               # test metrics, table printing, CSV saving
│   ├── visualization/
│   │   └── plotter.py              # 12 original publication-quality figures
│   └── utils/
│       └── logger.py               # Timestamped logging
├── notebooks/
│   └── fraud_detection_notebook.py # 14-cell walkthrough (740 lines)
│                                   # Abstract -> Intro -> Method -> Results -> Conclusion
├── tests/
│   ├── test_loader.py              # 11 unit tests
│   ├── test_preprocessor.py        # 13 unit tests
│   └── test_evaluator.py           # 12 unit tests
├── outputs/
│   ├── figures/                    # 11 PNG plots (auto-generated)
│   ├── models/                     # Saved .joblib best estimators
│   └── reports/                    # 16 CSV/TXT result tables
├── main.py                         # Entry point - full pipeline
├── requirements.txt
└── README.md
```

---

## How to Run

### Step 1 – Install dependencies
```bash
pip install -r requirements.txt
```

### Step 2 – Get the dataset
Option A (real dataset — recommended for submission):
```
Download creditcard.csv from:
https://www.kaggle.com/mlg-ulb/creditcardfraud
Place it in the fraud_detection/ root folder.
```
Option B (synthetic fallback — works immediately with no download):
```
The project auto-generates a realistic synthetic dataset if
creditcard.csv is not found. Runs without any setup.
```

### Step 3 – Run the full pipeline
```bash
cd fraud_detection
python main.py
```

### Step 4 – Step-by-step notebook walkthrough
```bash
python notebooks/fraud_detection_notebook.py
```

### Step 5 – Run unit tests
```bash
python -m unittest discover -s tests -v
```

---

## What Gets Generated

| Output | Location | Description |
|--------|----------|-------------|
| 11 PNG figures | outputs/figures/ | Class dist, amounts, features, heatmap, CV charts, confusion matrices, PR/ROC curves, feature importance |
| 2 trained models | outputs/models/ | logistic_regression_best.joblib, random_forest_best.joblib |
| 16 result tables | outputs/reports/ | Tables 1-16: descriptive stats, correlations, CV results, grid search params, classification reports, confusion matrices, metric comparison, feature importances |

---

## How to View Results

### View figures (Windows):
```
outputs\figures\  -> double-click any PNG
```
### View figures (Mac/Linux):
```bash
open outputs/figures/06_test_comparison.png    # Mac
eog  outputs/figures/06_test_comparison.png    # Linux
```
### View result tables:
```bash
# Open any CSV in Excel, LibreOffice, or:
python -c "import pandas as pd; print(pd.read_csv('outputs/reports/table13_metric_comparison.csv').to_string())"
```
### Key tables to check first:
```
outputs/reports/table13_metric_comparison.csv   <- final P/R/F1 comparison
outputs/reports/table03_cv_baseline.csv         <- 5-fold CV results
outputs/reports/table07_gridsearch_best_params.csv  <- best hyperparameters
outputs/reports/table08_randomsearch_best_params.csv <- randomized search results
outputs/reports/table09_search_comparison.csv   <- grid vs randomized comparison
outputs/reports/table15_feature_importance.csv  <- RF feature importances
```

---

## Task Requirements Coverage

| Requirement | Implemented Where |
|-------------|------------------|
| [R1] Dataset exploration | `src/data/preprocessor.py`, Notebook Cell 2, Tables 1-2 |
| [R2] Two classifiers in pipelines | `src/models/logistic_regression.py`, `src/models/random_forest.py` |
| [R3] 5-fold CV + 80/20 split | `src/evaluation/evaluator.py`, `src/data/preprocessor.py` |
| [R4] Preprocessing inside pipeline | StandardScaler as Step 1 in every Pipeline |
| [R5] Justify classifier choices | Docstrings in model files + Notebook Cell 4 |
| [R6] Grid Search + Randomized Search | `src/evaluation/evaluator.py` + `main.py` + Notebook Cells 7-8 |
| [R7] Justify parameter choices | `config/config.py` + Tables 5-6 in notebook |
| [R8] P/R/F1 in tables | 16 tables in notebook + saved to outputs/reports/ |
| [R9] Critical conclusions | Notebook Cell 13 (6 lessons + limitations + future) |
| [R10] APA 7th references | Notebook Cell 14 (all 6 required papers) |

---

## References (APA 7th)

Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002).
    SMOTE. *Journal of Artificial Intelligence Research, 16*, 321-357.

Hajek, P., Abedin, M. Z., & Sivarajah, U. (2022).
    *Information Systems Frontiers*, 1-19.

Lemaitre, G., Nogueira, F., & Aridas, C. K. (2017).
    *Journal of Machine Learning Research, 18*(17), 1-5.

Machine Learning Group – ULB. (n.d.).
    https://www.kaggle.com/mlg-ulb/creditcardfraud/

Pedregosa et al. (2011). *JMLR, 12*, 2825-2830.

Pozzolo, A. D., et al. (2015). *IEEE SSCI*, pp. 159-166.

Velarde, G., et al. (2024). *Intelligent Systems with Applications*.
