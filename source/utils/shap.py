import numpy as np
import pandas as pd
import shap
import torch
from imblearn.base import SamplerMixin
from sklearn.pipeline import Pipeline as SkPipeline

from source.utils.viz import bootstrap_ci


def _split_preprocessor_and_classifier(pipe):
    """
    Return (pre_no_sampler, classifier) where the preprocessor includes all steps
    before the final estimator except any imblearn samplers.
    Shares fitted step instances from pipe (no refit).
    """
    assert hasattr(pipe, "steps") and len(pipe.steps) >= 1, "Pipeline must have at least one step"
    pre_steps = []
    for name, step in pipe.steps[:-1]:
        if isinstance(step, SamplerMixin):
            continue  # samplers have no transform at inference
        pre_steps.append((name, step))
    pre = SkPipeline(pre_steps) if pre_steps else None
    clf = pipe.steps[-1][1]
    return pre, clf

def _get_feature_names_after_pre(pre, fallback_names, X_t):
    """
    Try to recover feature names after transformations, otherwise fall back.
    """
    try:
        names = pre.get_feature_names_out()
        return list(map(str, names))
    except Exception:
        if X_t.shape[1] == len(fallback_names):
            return list(map(str, fallback_names))
        return [f"feat_{i}" for i in range(X_t.shape[1])]

def _build_explainer_for_classifier(cfg, clf, X_bg_t, feature_names_t):
    if cfg.model in ['lightgbm', 'hgbc', 'rf', 'gbc']:
        return shap.TreeExplainer(clf, X_bg_t, feature_names=feature_names_t, model_output='raw')
    elif cfg.model in ['mlp']:
        return shap.DeepExplainer(clf.model_, torch.tensor(X_bg_t, dtype=torch.float32, device=clf.device))
    else:
        return shap.Explainer(clf, X_bg_t, feature_names=feature_names_t)

def _mean_abs_shap_per_feature(explanation) -> np.ndarray:
    """
    Return a vector [n_features] of mean |SHAP| over samples (and over outputs if multiclass).
    Handles both new Explanation objects and legacy list-of-arrays forms.
    """
    vals = np.array(explanation)
    if isinstance(vals, list):
        vals = np.stack(vals, axis=-1)  # (n_samples, n_features, n_outputs)
    vals = np.asarray(vals)
    abs_vals = np.abs(vals)

    if abs_vals.ndim == 3:  # (n_samples, n_features, n_outputs)
        per_feat = abs_vals.mean(axis=0).mean(axis=-1)  # (n_features,)
    elif abs_vals.ndim == 2:  # (n_samples, n_features)
        per_feat = abs_vals.mean(axis=0)                # (n_features,)
    elif abs_vals.ndim == 1:
        per_feat = abs_vals
    else:
        raise ValueError(f"Unexpected SHAP values shape: {abs_vals.shape}")
    return per_feat


def compute_split_SHAP_values(cfg, pipe, Xtr, Xte, yte, taxa_names, split_id, aggregate=True):
    pre, clf = _split_preprocessor_and_classifier(pipe)

    # Transform train/test with the fitted preprocessor
    Xtr_t = pre.transform(Xtr) if pre is not None else Xtr
    Xte_t = pre.transform(Xte) if pre is not None else Xte
    feature_names_t = _get_feature_names_after_pre(pre, taxa_names, Xtr_t if pre is not None else Xtr)

    # Background subset from transformed train
    bg_max = int(getattr(cfg, "shap_background_size", 128))
    rng = np.random.RandomState(cfg.random_state + split_id)
    if len(Xtr_t) > bg_max:
        bg_idx = rng.choice(len(Xtr_t), size=bg_max, replace=False)
        X_bg_t = Xtr_t[bg_idx]
    else:
        X_bg_t = Xtr_t

    eval_max = getattr(cfg, "shap_eval_size", None)
    X_eval_t = Xte_t if (eval_max is None) else Xte_t[:int(eval_max)]

    explainer = _build_explainer_for_classifier(
            cfg, clf, X_bg_t, feature_names_t,
        )
    if cfg.model in ['rf', 'hgbc', 'lightgbm']:
        sv = explainer.shap_values(X_eval_t, check_additivity=False)
    elif cfg.model in ['residual', 'mlp']:
        sv = explainer.shap_values(torch.tensor(X_eval_t, dtype=torch.float32, device=clf.device), check_additivity=True)
    else:
        sv = explainer.shap_values(X_eval_t)

    if aggregate:
        per_feat = _mean_abs_shap_per_feature(sv)
        names_used = getattr(sv, "feature_names", None)
        if names_used is None:
            names_used = feature_names_t
        split_importance = {str(n): float(v) for n, v in zip(names_used, per_feat)}

        return split_importance
    else:
        if cfg.model in ['residual', 'mlp']:
            return explainer(torch.tensor(X_eval_t, dtype=torch.float32, device=clf.device))
        elif cfg.model in ['rf', 'hgbc', 'lightgbm']:
            return explainer(X_eval_t, check_additivity=False)
        return explainer(X_eval_t)



def aggregate_SHAP_CV(cfg, shap_split_importances, ascending=False):
    # unify feature set
    all_features = sorted({f for d in shap_split_importances for f in d.keys()})
    # build matrix: rows = splits, cols = features
    mat = np.zeros((len(shap_split_importances), len(all_features)), dtype=float)
    for i, d in enumerate(shap_split_importances):
        for j, f in enumerate(all_features):
            mat[i, j] = d.get(f, 0.0)  # treat absent feature as 0 importance on that split

    # bootstrap CI per feature (over splits)
    imp_rows = []
    for j, f in enumerate(all_features):
        vals = mat[:, j].tolist()
        mean_j, (lo_j, hi_j) = bootstrap_ci(vals, rng=cfg.random_state)
        imp_rows.append({
                "feature": f,
                "mean_abs_shap": mean_j,
                "ci_lo": lo_j,
                "ci_hi": hi_j,
            })
    imp_df = pd.DataFrame(imp_rows).sort_values("mean_abs_shap", ascending=ascending)

    return imp_df


def compare_shaps(shaps_dic, feature_universe, model_weights=None):
    shap_dfs = list(shaps_dic.values())
    model_names = list(shaps_dic.keys())

    cols = []
    for df in shap_dfs:
        s = df.set_index("feature")["mean_abs_shap"]
        s = s.reindex(feature_universe, fill_value=0.0)
        denom = s.sum()
        s = s / denom if denom > 0 else s
        cols.append(s)

    all_shap = pd.concat(cols, axis=1)
    all_shap.columns = model_names

    mean_rel = all_shap.mean(axis=1)
    lo_rel = np.nanpercentile(all_shap.values, 5, axis=1)
    hi_rel = np.nanpercentile(all_shap.values, 95, axis=1)

    out = {}

    mean_shap = (
        pd.DataFrame({
            "feature": feature_universe,
            "mean_abs_shap": mean_rel.values,
            "ci_lo": lo_rel,
            "ci_hi": hi_rel,
        })
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )

    out['mean_shap'] = mean_shap

    if model_weights is not None:
        model_weights = pd.DataFrame(model_weights)
        model_weights = model_weights / model_weights.sum()
        weighted_mean_rel = (all_shap * model_weights).sum(axis=1)

        mean_shap_weighted = (
           pd.DataFrame({
               "feature": feature_universe,
               "mean_abs_shap": weighted_mean_rel.values,
           })
           .sort_values("mean_abs_shap", ascending=False)
           .reset_index(drop=True)
        )
        out['mean_shap_weighted'] = mean_shap_weighted

    ranks = all_shap.rank(axis=0, method="average", ascending=False)
    if model_weights is not None:
        rank_mean = ranks.copy()
        for model_name in rank_mean.columns: rank_mean[model_name] = rank_mean[model_name] * model_weights[model_name]
        rank_mean = rank_mean.mean(axis=1)
    else:
        rank_mean = ranks.mean(axis=1)
    rank_agg = (
        pd.DataFrame({"feature": feature_universe, "mean_rank": rank_mean.values, 'min_rank': ranks.min(axis=1),
                      'max_rank': ranks.max(axis=1)})
        .sort_values("mean_rank", ascending=True)
        .reset_index(drop=True)
    )
    out['rank_shap'] = rank_agg
    return out