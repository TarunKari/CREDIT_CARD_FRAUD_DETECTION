

from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config.config import RF_DEFAULT_PARAMS, RF_PARAM_GRID
from src.utils.logger import get_logger

log = get_logger(__name__)


def build_rf_pipeline(**override_params) -> Pipeline:
   
    params = {**RF_DEFAULT_PARAMS, **override_params}
    log.info("Building Random Forest pipeline | params=%s", params)

    pipeline = Pipeline(
        steps=[
            ("scaler",     StandardScaler()),
            ("classifier", RandomForestClassifier(**params)),
        ]
    )
    return pipeline


def get_rf_param_grid() -> dict:
    """Return the hyperparameter grid for GridSearchCV."""
    return RF_PARAM_GRID


def get_feature_importances(pipeline: Pipeline, feature_names: list) -> list:
   
    clf = pipeline.named_steps["classifier"]
    importances = clf.feature_importances_
    ranked = sorted(
        zip(feature_names, importances),
        key=lambda t: t[1],
        reverse=True,
    )
    return ranked
