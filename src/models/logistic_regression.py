

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config.config import LR_DEFAULT_PARAMS, LR_PARAM_GRID
from src.utils.logger import get_logger

log = get_logger(__name__)


def build_lr_pipeline(**override_params) -> Pipeline:
    
    params = {**LR_DEFAULT_PARAMS, **override_params}
    log.info("Building Logistic Regression pipeline | params=%s", params)

    pipeline = Pipeline(
        steps=[
            ("scaler",     StandardScaler()),
            ("classifier", LogisticRegression(**params)),
        ]
    )
    return pipeline


def get_lr_param_grid() -> dict:
    """Return the hyperparameter grid for GridSearchCV."""
    return LR_PARAM_GRID
