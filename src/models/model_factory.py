

from __future__ import annotations

from sklearn.pipeline import Pipeline

from .logistic_regression import build_lr_pipeline, get_lr_param_grid
from .random_forest       import build_rf_pipeline, get_rf_param_grid
from src.utils.logger import get_logger

log = get_logger(__name__)

# Registry: name -> (pipeline_builder_fn, param_grid_fn)
_REGISTRY: dict[str, tuple] = {
    "logistic_regression": (build_lr_pipeline, get_lr_param_grid),
    "random_forest":       (build_rf_pipeline, get_rf_param_grid),
}


def list_models() -> list[str]:
    """Return names of all registered models."""
    return list(_REGISTRY.keys())


def build_pipeline(model_name: str, **override_params) -> Pipeline:
    
    _check_name(model_name)
    builder_fn, _ = _REGISTRY[model_name]
    log.info("Factory building pipeline for '%s'.", model_name)
    return builder_fn(**override_params)


def get_param_grid(model_name: str) -> dict:
    """Return the hyperparameter search grid for a named model."""
    _check_name(model_name)
    _, grid_fn = _REGISTRY[model_name]
    return grid_fn()


def _check_name(name: str) -> None:
    if name not in _REGISTRY:
        raise ValueError(
            f"Unknown model '{name}'. Available: {list(_REGISTRY.keys())}"
        )
