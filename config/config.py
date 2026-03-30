

from pathlib import Path

# Paths
ROOT_DIR    = Path(__file__).resolve().parent.parent
DATA_DIR    = ROOT_DIR                          
OUTPUT_DIR  = ROOT_DIR / "outputs"
FIG_DIR     = OUTPUT_DIR / "figures"
MODEL_DIR   = OUTPUT_DIR / "models"
REPORT_DIR  = OUTPUT_DIR / "reports"

DATASET_FILENAME = "creditcard.csv"
DATASET_PATH     = DATA_DIR / DATASET_FILENAME

KAGGLE_DATASET = "mlg-ulb/creditcardfraud"

# Data split
TEST_SIZE    = 0.20
RANDOM_STATE = 42

# Cross-validation
CV_FOLDS     = 5
CV_SCORING   = "f1"         
N_JOBS       = -1          

# Feature engineering
TARGET_COL   = "Class"
DROP_COLS    = []            
SCALE_COLS   = None          

# Logistic Regression – default & grid
LR_DEFAULT_PARAMS = dict(
    penalty="l2",
    solver="lbfgs",
    class_weight="balanced",
    max_iter=1000,
    random_state=RANDOM_STATE,
)

LR_PARAM_GRID = {
    "classifier__C":            [0.001, 0.01, 0.1, 1, 10, 100],
    "classifier__max_iter":     [500, 1000],
    "classifier__class_weight": ["balanced", None],
}

# Random Forest – default & grid
RF_DEFAULT_PARAMS = dict(
    class_weight="balanced",
    random_state=RANDOM_STATE,
    n_jobs=N_JOBS,
)

RF_PARAM_GRID = {
    "classifier__n_estimators":     [100, 300],
    "classifier__max_depth":        [None, 10, 20],
    "classifier__min_samples_leaf": [1, 2, 4],
    "classifier__class_weight":     ["balanced", None],
}

# Evaluation
EVAL_METRICS      = ["precision", "recall", "f1"]
MINORITY_CLASS    = 1       # fraud label
DECISION_THRESHOLD = 0.5

# Plotting
FIGURE_DPI  = 150
FIGURE_EXT  = "png"
COLOR_FRAUD = "#E85D04"     # IU orange
COLOR_LEGIT = "#2B4590"     # deep blue
PALETTE     = [COLOR_FRAUD, COLOR_LEGIT, "#2ECC71", "#9B59B6"]


RANDOM_SEARCH_N_ITER = 20

LR_RANDOM_SEARCH_DIST = {
    # Log-uniform distribution: samples C values evenly on a log scale
    # across a wide range [1e-4, 1e2] to explore regularisation broadly.
    "classifier__C":            [1e-4, 1e-3, 0.01, 0.1, 1, 10, 50, 100],
    "classifier__max_iter":     [500, 1000],
    "classifier__class_weight": ["balanced", None],
}

RF_RANDOM_SEARCH_DIST = {
    # n_estimators: more trees = lower variance; 50-500 covers fast to accurate.
    "classifier__n_estimators":     [50, 100, 200, 300, 500],
    # max_depth: None lets trees grow fully (risk of overfit on imbalanced data).
    "classifier__max_depth":        [None, 5, 10, 15, 20, 30],
    # min_samples_leaf: higher values smooth boundaries, reduce overfit.
    "classifier__min_samples_leaf": [1, 2, 4, 8],
    # max_features: subset of features per split; 'sqrt' is standard for RF.
    "classifier__max_features":     ["sqrt", "log2", 0.5],
    "classifier__class_weight":     ["balanced", None],
}

LR_FAST_GRID = {
    "classifier__C":            [0.1, 1.0, 10.0],
    "classifier__class_weight": ["balanced"],
}

RF_FAST_GRID = {
    "classifier__n_estimators":     [100, 200],
    "classifier__max_depth":        [10, 20],
    "classifier__class_weight":     ["balanced"],
}
