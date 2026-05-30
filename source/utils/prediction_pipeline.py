import os

import matplotlib.pyplot as plt

plt.rcParams["figure.dpi"] = 120
plt.rcParams["figure.figsize"] = (6, 4)

from sklearn.base import BaseEstimator
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from source.classifiers import MLPClassifier
from lightgbm import LGBMClassifier
from sklearn.dummy import DummyClassifier

from source.utils.config import Config
from source.utils.preprocessing import CompositionalTransformer

from source.classifiers import StratifiedClassifier, UniformClassifier
from source.oversampler import PhyloMix, TaxaPLN, LatentTreeProportion, FlareTransferSpecificTaxaPLN
from source.utils.transformer import InplaceTransformer, InplaceConstant, TaxonomicAggregation

from imblearn.under_sampling import RandomUnderSampler
from imblearn.pipeline import Pipeline as ImbPipeline

def build_estimator(model_name: str, cfg: Config, n_classes: int, taxa_full_names: list) -> BaseEstimator:
    if model_name == "logreg":
        p = cfg.logreg_params.copy()
        clf = LogisticRegression(**p)
    elif model_name == "rf":
        p = cfg.rf_params.copy()
        clf = RandomForestClassifier(**p)
    elif model_name == "mlp":
        p = cfg.mlp_params.copy()
        clf = MLPClassifier(**p)
    elif model_name == 'lightgbm':
        p = cfg.lightgbm_params.copy()
        p['verbosity'] = -1
        clf = LGBMClassifier(**p)
    elif model_name == "stratified":
        clf = StratifiedClassifier(random_state=cfg.random_state)
    elif model_name == "majority":
        p = cfg.majority_params.copy()
        clf = DummyClassifier(strategy=p.get("strategy", "most_frequent"), random_state=cfg.random_state)
    elif model_name == "uniform":
        p = cfg.uniform_params.copy()
        clf = UniformClassifier(random_state=cfg.random_state)

    else:
        raise ValueError(f"Unknown model: {model_name}")
    return clf


def build_pipeline(cfg: Config, n_classes: int, taxa_names = None, n_counts = -1, path = None, filter_features = None, cov_only = 0):
    steps = []

    # Start with standardizing age and log_month covariates if present
    if "age" in cfg.covariates:
        age_idx = cfg.covariates.index("age") + n_counts
        steps.append(("age_preproc", InplaceTransformer(col=age_idx, transformer=StandardScaler())))
    if "log_month" in cfg.covariates:
        time_idx = cfg.covariates.index("log_month") + n_counts
        steps.append(("time_preproc", InplaceTransformer(col=time_idx, transformer=StandardScaler())))

    # Handle imbalance if specified
    if cfg.oversample_multiplier > 1.0 and cov_only >= 0:
        if path is None:
            raise 'Path for saving TaxaPLN must be specified.'
        if cfg.oversample == "phylomix":
            oversampler = PhyloMix(
                sampling_strategy='minority', #'not majority' if cfg.balanced_oversampler else 'minority',
                taxa_names=taxa_names,
                covariate_names=cfg.covariates,
                random_state=cfg.random_state,
                augmentation_ratio=cfg.oversample_multiplier
            )
        elif cfg.oversample == "taxapln":
            oversampler = TaxaPLN(
                sampling_strategy='minority', #'not majority' if cfg.balanced_oversampler else 'minority',
                multiplier=cfg.oversample_multiplier,
                taxa_names=taxa_names,
                covariate_names=cfg.covariates,
                n_counts=n_counts,
                save_path=path,
                random_state=cfg.random_state,
                device='cuda'
            )
        elif cfg.oversample == 'specific':
            os.makedirs('transferspecific_taxapln_cache', exist_ok=True)
            oversampler = FlareTransferSpecificTaxaPLN(
                sampling_strategy='minority', #'not majority' if cfg.balanced_oversampler else 'minority',
                multiplier=cfg.oversample_multiplier,
                taxa_names=taxa_names,
                covariate_names=cfg.covariates,
                n_counts=n_counts,
                save_path=path.replace('taxapln_cache', 'transferspecific_taxapln_cache'),
                taxonomic_level='t',
                random_state=cfg.random_state,
                n_epochs=cfg.transfer_epochs,
                device='cuda'
            )
        steps.append(("all_oversampler", oversampler))
    elif cfg.undersample:
        steps.append(("RUS", RandomUnderSampler(sampling_strategy='auto', random_state=0)))

    # Preprocess counts into latent proportions if needed
    if cfg.transform == 'taxapln':
        lp_transformer = LatentTreeProportion(
            taxa_names=taxa_names,
            covariate_names=cfg.covariates,
            random_state=cfg.random_state,
            device='cuda',
            save_path=path
        )
        steps.append(("lp_transformer", lp_transformer))

    # Taxonomic aggregation if needed
    if cfg.aggregate_level != 't':
        aggregator = TaxonomicAggregation(
            taxa_names=taxa_names,
            covariate_names=cfg.covariates,
            aggregation_level=cfg.aggregate_level,
            filter_features=filter_features
        )
        # Update n_counts and taxa_names after aggregation to match the new data shape
        n_counts = len(aggregator.aggregated_names_)
        taxa_names = aggregator.aggregated_names_
        steps.append(("taxa_agg", aggregator))

    # Handle count preprocessing through CLR if not relative
    if cfg.transform != 'relative':
        # Preprocessing for counts, excludes covariates with n_counts
        steps.append(("counts_comp", CompositionalTransformer(method=cfg.transform, pseudocount=cfg.pseudocount, n_counts=n_counts)))

    # Remove log_month covariate if present, since it's the predictive target and was only used for oversampling
    if "log_month" in cfg.covariates:
        time_idx = cfg.covariates.index("log_month") + n_counts
        steps.append(("remove_log_month", InplaceConstant(col=time_idx, value=0.0)))
    # If covariates are not to be used at all, mask them all
    if not cfg.use_covariates or cov_only == -1:
        for covariate in cfg.covariates:
            covariate_idx = cfg.covariates.index(covariate) + n_counts
            steps.append((f"no_cov_{covariate}", InplaceConstant(col=covariate_idx, value=0.0)))
    # If covariate mode is on 1 (only covariates, no counts), mask all count features
    if cov_only == 1:
        for i in range(n_counts):
            steps.append((f"no_count_{i}", InplaceConstant(col=i, value=0.0)))
    steps.append(("clf", build_estimator(cfg.model, cfg, n_classes, taxa_names)))
    return ImbPipeline(steps), taxa_names