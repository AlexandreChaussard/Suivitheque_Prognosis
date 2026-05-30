import os
import copy

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from sklearn.preprocessing import label_binarize
from sklearn.metrics import roc_auc_score, average_precision_score

from source.utils.prediction_pipeline import build_pipeline
from source.utils.config import Config
from source.utils.preprocessing import precode_data
from source.utils.cache import hash_dataset, load_or_fit_split


def train_and_validate(
        cfg: Config,
        counts: pd.DataFrame,
        labels: pd.Series | np.ndarray,
        X_test: pd.DataFrame,
        y_test: pd.Series | np.ndarray,
        covariates: pd.DataFrame | None = None,
        covariates_test: pd.DataFrame | None = None,
        shap_file: str = 'SHAP.csv',
        top_k: int = -1,
        n_boot: int = 2000,
        alpha: float = 0.05,
        cov_only: int = 0,
        method: str = 'bootstrap',
        subsample_frac: float = 0.9,
):
    # --- FEATURE ORDERING (exact full-lineage match) ---
    shap_features = pd.read_csv(shap_file, index_col=0)['feature'].tolist()
    if top_k < 0:
        top_k = len(shap_features)
    selected = shap_features[:top_k]

    # Keep only count columns whose full name is exactly a selected SHAP feature, ordered by SHAP rank.
    cols = set(counts.columns)
    keep_cols = [f for f in selected if f in cols]
    missing = [f for f in selected if f not in cols]
    counts = counts[keep_cols]
    X_test = X_test[keep_cols]
    print(f'Using top {top_k} SHAP features -> {len(keep_cols)} matched exactly '
          f'({len(missing)} not found in count columns)')

    # --- ENCODE TRAIN AND TEST IN A SHARED LABEL SPACE ---
    X_tr, y_tr, cov_tr, _, _, classes, n_classes, le = precode_data(
        counts, labels, covariates
    )
    # Reuse the fitted label encoder so test labels map to the same indices
    X_te = X_test.values.astype(float)
    y_te = le.transform(np.asarray(y_test))
    if covariates_test is not None:
        cov_te = covariates_test.values.astype(float)

    taxa_names = counts.columns.tolist()
    if cov_tr is not None:
        cov_names = covariates.columns.tolist()
        cfg.covariates = cov_names
        X_tr_full = np.hstack([X_tr, cov_tr])
        X_te_full = np.hstack([X_te, cov_te])
        feature_names_full = taxa_names + cov_names
        n_counts = X_tr.shape[1]
    else:
        cov_names = []
        X_tr_full, X_te_full = X_tr, X_te
        feature_names_full = taxa_names
        n_counts = X_tr.shape[1]

    # --- SINGLE FIT ON ALL TRAINING DATA ---
    data_fp = hash_dataset(X_tr_full, y_tr, feature_names_full)
    os.makedirs('taxapln_cache', exist_ok=True)
    taxapln_fp = hash_dataset(X_tr_full, np.ones(len(X_tr_full)), feature_names_full)

    pipe, taxa_names_agg = build_pipeline(
        cfg=cfg,
        n_classes=n_classes,
        taxa_names=taxa_names,
        n_counts=n_counts,
        cov_only=cov_only,
        path=f'taxapln_cache/taxapln_extval_{taxapln_fp}_covOnly{cov_only}_{cfg.random_state}',
    )
    pipe = load_or_fit_split(
        cfg, X_tr_full, y_tr, data_fp, 0, np.arange(len(X_tr_full)), pipe,
    )

    # --- PREDICT ON EXTERNAL TEST SET ---
    proba = pipe.predict_proba(X_te_full)

    # --- STRATIFIED RESAMPLING OVER THE TEST SET (classifier fixed) ---
    # method='bootstrap': n-out-of-n with replacement.
    # method='holdout'  : m-out-of-n without replacement (m = subsample_frac * n per class).
    rng = np.random.default_rng(cfg.random_state)
    classes_order = np.arange(n_classes)
    y_bin = label_binarize(y_te, classes=classes_order)
    if y_bin.ndim == 2 and y_bin.shape[1] == 1 and proba.shape[1] == 2:
        y_bin = np.hstack([1 - y_bin, y_bin])

    # Indices grouped by class, for stratified resampling
    idx_by_class = [np.where(y_te == c)[0] for c in classes_order]

    replace = method == 'bootstrap'
    sizes = [len(ix) if replace else max(1, int(round(subsample_frac * len(ix))))
             for ix in idx_by_class]
    scale = 1.0 if replace else np.sqrt(sum(sizes) / len(y_te))  # sqrt(m/n) correction for Politis-Romano-Wolf in hold-out

    boot = {f'roc_{c}': [] for c in classes_order}
    boot.update({f'pr_{c}': [] for c in classes_order})
    boot['roc_macro'], boot['pr_macro'] = [], []

    for _ in tqdm(range(n_boot), desc=method):
        bidx = np.concatenate([rng.choice(ix, size=s, replace=replace)
                               for ix, s in zip(idx_by_class, sizes)])
        yb, pb = y_te[bidx], proba[bidx]
        yb_bin = y_bin[bidx]

        roc_c, pr_c = [], []
        for j, c in enumerate(classes_order):
            yj = yb_bin[:, j]
            if 0 < yj.sum() < yj.size:                       # both classes present
                roc = roc_auc_score(yj, pb[:, j])
                ap = average_precision_score(yj, pb[:, j])
            else:
                roc = ap = np.nan
            boot[f'roc_{c}'].append(roc)
            boot[f'pr_{c}'].append(ap)
            roc_c.append(roc); pr_c.append(ap)
        boot['roc_macro'].append(np.nanmean(roc_c))
        boot['pr_macro'].append(np.nanmean(pr_c))

    # --- AGGREGATE: point estimate on full test + rescaled percentile CI in hold-out ---
    def summarize(key, point):
        arr = np.asarray(boot[key], dtype=float)
        q_lo, q_hi = np.nanpercentile(arr, [100 * alpha / 2, 100 * (1 - alpha / 2)])
        lo = point - scale * (q_hi - point)
        hi = point - scale * (q_lo - point)
        return point, lo, hi

    rows = {}
    for j, c in enumerate(classes_order):
        yj = y_bin[:, j]
        p_roc = roc_auc_score(yj, proba[:, j]) if 0 < yj.sum() < yj.size else np.nan
        p_pr = average_precision_score(yj, proba[:, j]) if yj.sum() > 0 else np.nan
        rows[f'roc_{classes[c]}'] = summarize(f'roc_{c}', p_roc)
        rows[f'pr_{classes[c]}'] = summarize(f'pr_{c}', p_pr)
    rows['roc_macro'] = summarize('roc_macro', np.nanmean(
        [roc_auc_score(y_bin[:, j], proba[:, j]) for j in classes_order
         if 0 < y_bin[:, j].sum() < y_bin[:, j].size]))
    rows['pr_macro'] = summarize('pr_macro', np.nanmean(
        [average_precision_score(y_bin[:, j], proba[:, j]) for j in classes_order
         if y_bin[:, j].sum() > 0]))

    results = pd.DataFrame(rows, index=['mean', 'ci_lo', 'ci_hi']).T
    print(results.round(3))
    return results, proba