from __future__ import annotations
from dataclasses import dataclass

@dataclass
class Config:

    # General
    random_state: int = 42
    progress_bars: bool = True
    artifacts_dir: str = "artifacts_default"

    # Preprocessing
    transform: str = "clr"    # to pick in: "none", "relative", "clr"
    pseudocount: float = 0.5  # pseudo-count for CLR

    # Model choice: one of "logreg", "lightgbm", "mlp", "rf"
    model: str = "logreg"

    # Cross‑validation
    cv_folds: int = 5
    cv_repeats: int = 10

    # Imbalance strategy
    undersample: bool = False
    oversample: str = "phylomix"
    oversample_multiplier: float = 0.0
    balanced_oversampler: bool = False

    # Covariates
    use_covariates = True
    covariates = None

    # Taxonomic aggregation level: one of 'p','c','o','f','g','s','t'
    aggregate_level: str = 't'

    # Defaults (used when not searching)
    logreg_params = {
        "C": 1.0,
        "penalty": "l2",
        "solver": "lbfgs",
        "max_iter": 2000,
        "class_weight": None,
        "n_jobs": -1,
    }

    rf_params = {}
    lightgbm_params = {}
    mlp_params = {}

    dummy_params = {
        "strategy": "stratified",
        "random_state": random_state,
    }

    majority_params = {
        "strategy": "most_frequent",
        "random_state": random_state,
    }

    uniform_params = {
        "strategy": "uniform",
        "random_state": random_state,
    }