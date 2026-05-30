import os
import copy

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams["figure.dpi"] = 120
plt.rcParams["figure.figsize"] = (6, 4)
from tqdm.auto import tqdm

from sklearn.preprocessing import label_binarize
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    roc_curve, precision_recall_curve, balanced_accuracy_score, matthews_corrcoef, mean_absolute_error
)

from source.utils.prediction_pipeline import build_pipeline
from source.utils.viz import bootstrap_ci, plot_roc_aggregated, get_youden_j
from source.utils.config import Config
from source.utils.preprocessing import precode_data, CompositionalTransformer
from source.utils.transformer import TaxonomicAggregation
from source.utils.shap import compute_split_SHAP_values, aggregate_SHAP_CV
from source.utils.cache import hash_dataset, load_or_fit_split

import inspect
import seaborn as sns
import shap as shap_package
import torch


def run_classification_repeated_cv(
        cfg: Config,
        counts: pd.DataFrame,
        labels: pd.Series | np.ndarray,
        covariates: pd.DataFrame | None = None,
        metrics=('roc', 'pr', 'balanced_accuracy', 'matthews', 'shap'),
        plots: bool = True,
        mc_eval: int = 8,
        skip=0,
        select_features = 0,
        cov_only=0,
):
    X_counts, y, cov_arr, y_bin, sample_ids, classes, n_classes, le = precode_data(
        counts, labels, covariates
    )

    taxa_names = counts.columns.tolist()
    if cov_arr is not None:
        cov_names = covariates.columns.tolist()
        cfg.covariates = cov_names
        X_full = np.hstack([X_counts, cov_arr])
        feature_names_full = taxa_names + cov_names
        n_counts = X_counts.shape[1]
    else:
        cov_names = []
        X_full = X_counts
        feature_names_full = taxa_names
        n_counts = X_counts.shape[1]

    if select_features > 0:
        cfg_select = copy.deepcopy(cfg)

    data_fp = hash_dataset(X_full, y, feature_names_full)
    os.makedirs('taxapln_cache', exist_ok=True)

    # Dictionary for split-level metrics, before aggregation across CV reps
    metrics_per_split = {}
    if 'shap' in metrics:
        metrics_per_split['shap'] = []
        metrics_per_split['shap_rank'] = []
        shap_fig, shap_ax = plt.subplots(figsize=(6, 10))

        all_shaps_dfs = []
        all_data_dfs = []

    all_pred_rows = []

    cv = RepeatedStratifiedKFold(
        n_splits=cfg.cv_folds,
        n_repeats=cfg.cv_repeats,
        random_state=cfg.random_state
    )
    pbar = tqdm(cv.split(X_full, y),
                total=cfg.cv_folds * cfg.cv_repeats,
                bar_format='{l_bar}{bar:25}{r_bar}{bar:-10b}')

    # --- PREDICTION OVER FOLDS ---
    for split_id, (tr_idx, te_idx) in enumerate(pbar):
        if split_id < skip:
            continue
        Xtr, Xte = X_full[tr_idx], X_full[te_idx]
        ytr, yte = y[tr_idx], y[te_idx]

        taxapln_fp = hash_dataset(Xtr, np.ones(len(X_full)), feature_names_full)
        if select_features > 0:
            # --- INNER CV: stable feature selection on the outer training fold only ---
            inner_K = 5
            inner_R = 5
            inner_cv = RepeatedStratifiedKFold(
                n_splits=inner_K, n_repeats=inner_R,
                random_state=cfg_select.random_state + split_id
            )

            feature_names_select_inner = None
            inner_shap_per_split = []  # list of {feature: mean_abs_shap}, one per inner fold

            for inner_id, (in_tr, in_va) in enumerate(inner_cv.split(Xtr, ytr)):
                Xin_tr, yin_tr = Xtr[in_tr], ytr[in_tr]
                Xin_va, yin_va = Xtr[in_va], ytr[in_va]

                inner_taxapln_fp = hash_dataset(Xin_tr, np.ones(len(Xin_tr)), feature_names_full)
                pipe_inner, taxa_names_agg_inner = build_pipeline(
                    cfg=cfg_select,
                    n_classes=n_classes,
                    taxa_names=taxa_names,
                    n_counts=n_counts,
                    cov_only=cov_only,
                    path=f'taxapln_cache/taxapln_inner_{inner_taxapln_fp}_{split_id}_{inner_id}_{cfg_select.random_state}',
                )
                if feature_names_select_inner is None:
                    feature_names_select_inner = taxa_names_agg_inner + cov_names
                pipe_inner = load_or_fit_split(
                    cfg_select, Xin_tr, yin_tr,
                    data_fp + f'_inner_{split_id}', inner_id, in_tr, pipe_inner, pbar=pbar,
                )

                # SHAP evaluated on inner *validation* fold (held-out within outer training)
                shaps_inner = compute_split_SHAP_values(
                    cfg_select, pipe_inner, Xin_tr, Xtr, ytr,
                    feature_names_select_inner, inner_id, aggregate=True,
                )
                inner_shap_per_split.append(shaps_inner)

            # --- POOL: average within each inner repetition first, then across repetitions ---
            all_features_inner = sorted({f for d in inner_shap_per_split for f in d.keys()})
            n_feat = len(all_features_inner)
            fidx = {f: i for i, f in enumerate(all_features_inner)}

            # Build (n_inner_splits, n_features) matrix
            shap_mat = np.zeros((len(inner_shap_per_split), n_feat), dtype=float)
            for i, d in enumerate(inner_shap_per_split):
                for f, v in d.items():
                    shap_mat[i, fidx[f]] = v

            # Average within each inner repetition (chunks of inner_K folds)
            rep_means = np.stack([
                shap_mat[r * inner_K:(r + 1) * inner_K].mean(axis=0)
                for r in range(inner_R)
            ], axis=0)  # shape (inner_R, n_feat)

            # Mean and percentile CI across the inner_R repetition-level vectors
            mean_imp = rep_means.mean(axis=0)
            ci_lo = np.percentile(rep_means, 2.5, axis=0)
            ci_hi = np.percentile(rep_means, 97.5, axis=0)

            inner_imp_df = pd.DataFrame({
                'feature': all_features_inner,
                'mean_abs_shap': mean_imp,
                'ci_lo': ci_lo,
                'ci_hi': ci_hi,
            }).sort_values('mean_abs_shap', ascending=False).reset_index(drop=True)
            inner_imp_df['rank'] = inner_imp_df['mean_abs_shap'].rank(ascending=False)
            inner_imp_df.to_csv(
                cfg_select.artifacts_dir
                + f'/shap_importance_inner_{cfg_select.model}_outer{split_id}_covOnly{cov_only}__{taxapln_fp}.csv',
                index=False,
            )

            top_features = inner_imp_df.head(select_features)['feature'].tolist()
            top_features = pd.read_csv('SHAP.csv')['feature'].head(select_features).tolist() # override with external SHAP ranking for testing)
            top_covs = [f for f in cov_names if f in top_features]
            top_taxa = [f for f in feature_names_select_inner if f in top_features and f not in cov_names]
            top_features_ordered = top_taxa + top_covs
            assert len(top_features_ordered) == select_features, (
                f"selected {len(top_features_ordered)} != {select_features}"
            )

            # --- OUTER LR/LightGBM on selected features ---
            aggregator = TaxonomicAggregation(
                taxa_names=taxa_names,
                covariate_names=cfg_select.covariates,
                aggregation_level=cfg_select.aggregate_level,
                filter_features=top_features_ordered,
            )
            Xtr = aggregator.transform(Xtr)
            Xte = aggregator.transform(Xte)

            cfg.model = 'lightgbm'
            cfg.oversample_multiplier = -1.0
            cfg.aggregate_level = 't'
            cfg.covariates = top_covs
            feature_hash = hash(tuple(sorted(top_features_ordered)))
            pipe, taxa_names_agg = build_pipeline(
                cfg=cfg,
                n_classes=n_classes,
                taxa_names=top_taxa,
                n_counts=len(top_taxa),
                cov_only=cov_only,
                path=f'taxapln_cache/taxapln_filtered_{taxapln_fp}_{split_id}_covOnly{cov_only}__{cfg.random_state}_{select_features}_{feature_hash}',
            )
            feature_names_full = taxa_names_agg + cfg.covariates
            pipe = load_or_fit_split(
                cfg, Xtr, ytr,
                data_fp + f'_filtered_{select_features}_{feature_hash}',
                split_id, tr_idx, pipe, pbar=pbar,
            )
        # Simple Stratified CV without feature selection
        else:
            pipe, taxa_names_agg = build_pipeline(
                cfg=cfg,
                n_classes=n_classes,
                taxa_names=taxa_names,
                n_counts=n_counts,
                cov_only=cov_only,
                path='taxapln_cache/taxapln_' + taxapln_fp + "_" + str(split_id) + f"_covOnly{cov_only}_" + str(cfg.random_state),
            )
            feature_names_full = taxa_names_agg + cov_names
            pipe = load_or_fit_split(cfg, Xtr, ytr, data_fp, split_id, tr_idx, pipe, pbar=pbar)

        if inspect.getfullargspec(pipe.predict_proba).args.count('mc_eval') > 0:
            proba = pipe.predict_proba(Xte, mc_eval=mc_eval)
            preds_idx = pipe.predict(Xte, mc_eval=mc_eval)
        else:
            proba = pipe.predict_proba(Xte)
            preds_idx = pipe.predict(Xte)

        if 'shap' in metrics:
            shaps = compute_split_SHAP_values(cfg, pipe, Xtr, Xte, yte, feature_names_full, split_id, aggregate=True)
            metrics_per_split['shap'] += [shaps]
            df_shaps = pd.DataFrame(pd.Series(shaps, index=shaps.keys())).reset_index()
            df_shaps.columns = ['feature', 'importance']
            df_shaps['rank'] = df_shaps['importance'].rank(ascending=False)
            shap_ranks = {f: r for f, r in zip(df_shaps['feature'], df_shaps['rank'])}
            metrics_per_split['shap_rank'] += [shap_ranks]

            signed_shaps = compute_split_SHAP_values(cfg, pipe, Xtr, Xte, yte, feature_names_full, split_id, aggregate=False)
            if signed_shaps.feature_names is None:
                signed_shaps.feature_names = feature_names_full
            assert (signed_shaps.feature_names == feature_names_full)

            clean_names = [f.split('|')[-1][2:].replace('_', ' ') if '|' in f else f for f in
                           signed_shaps.feature_names]

            # Handle 3D tensor of SHAP multiclass or MLP output
            shap_vals = signed_shaps.values
            if shap_vals.ndim == 3:
                # In binary cases, any of the two classes can be used so we take the remission class
                shap_vals = shap_vals[:, :, 1]

            df_split_shaps = pd.DataFrame(shap_vals, columns=clean_names, index=te_idx)
            all_shaps_dfs.append(df_split_shaps)

            if hasattr(signed_shaps, 'data') and signed_shaps.data is not None:
                if isinstance(signed_shaps.data, torch.Tensor):
                    data_array = signed_shaps.data.cpu().numpy()
                else:
                    data_array = signed_shaps.data
                df_split_data = pd.DataFrame(data_array, columns=clean_names, index=te_idx)
                all_data_dfs.append(df_split_data)

        for i, idx in enumerate(te_idx):
            row = {
                'split': split_id,
                'sample_id': sample_ids[idx],
                'true_label': le.inverse_transform([y[idx]])[0],
                'pred_label': classes[preds_idx[i]],
                'true_idx': y[idx],
                'pred_idx': preds_idx[i]
            }
            for k, c in enumerate(classes):
                row[f'proba_{c}'] = proba[i, k]
            all_pred_rows.append(row)

    # --- METRICS CALCULATION POOLED BY CV REPETITION ---
    if 'shap' in metrics:
        df_shaps_concat = pd.concat(all_shaps_dfs)
        # Since Stratified CV leads to only 1 prediction per repetition, global average is equivalent to per-repetition average
        mean_shaps_df = df_shaps_concat.fillna(0).groupby(level=0).mean().sort_index()

        if all_data_dfs:
            df_data_concat = pd.concat(all_data_dfs)
            mean_data_df = df_data_concat.groupby(level=0).mean().fillna(0).sort_index()
            mean_data_df = mean_data_df[mean_shaps_df.columns]
            data_values = mean_data_df.values
        else:
            data_values = None

        mean_explanation = shap_package.Explanation(
            values=mean_shaps_df.values,
            data=data_values,
            feature_names=list(mean_shaps_df.columns)
        )

        shap_package.plots.beeswarm(
            mean_explanation,
            ax=shap_ax,
            plot_size=None,
            show=False,
            max_display=len(mean_shaps_df.columns),
            color_bar_label='Log-ratio Abundance / Covariate Value',
            alpha=0.8,
        )

        shap_ax.set_xlabel(
            "SHAP value\n"
            r"$\longleftarrow$ Promotes Relapse     |     Promotes Remission $\longrightarrow$",
            fontsize=10
        )

        plt.savefig(
            cfg.artifacts_dir + f'/{cfg.model}_SHAP_{cfg.oversample}_x{cfg.oversample_multiplier}_{cfg.transform}_{cfg.cv_repeats}_{data_fp}_f{len(counts.columns) + len(covariates.columns)}.pdf',
            bbox_inches='tight',
        )

    df_preds = pd.DataFrame(all_pred_rows)
    df_preds['repetition'] = df_preds['split'] // cfg.cv_folds

    metrics_per_rep = {m: [] for m in metrics if m != 'shap'}
    if plots:
        metrics_per_rep['fpr'] = []
        metrics_per_rep['tpr'] = []
        metrics_per_rep['precisions'] = []
        metrics_per_rep['recalls'] = []

    for rep in sorted(df_preds['repetition'].unique()):
        rep_df = df_preds[df_preds['repetition'] == rep]

        yte = rep_df['true_idx'].values
        preds_idx = rep_df['pred_idx'].values
        proba = rep_df[[f'proba_{c}' for c in classes]].values

        if 'balanced_accuracy' in metrics:
            metrics_per_rep['balanced_accuracy'] += [balanced_accuracy_score(yte, preds_idx)]
        if 'matthews' in metrics:
            metrics_per_rep['matthews'] += [matthews_corrcoef(yte, preds_idx)]
        if 'mae' in metrics:
            metrics_per_rep['mae'] += [mean_absolute_error(yte, preds_idx)]

        if 'roc' in metrics:
            if n_classes == 2:
                metrics_per_rep['roc'] += [roc_auc_score(yte, proba[:, 1])]
            else:
                classes_order = np.arange(n_classes)
                if 'roc_micro' not in metrics_per_rep:
                    metrics_per_rep['roc_micro'] = []
                    metrics_per_rep['roc_macro'] = []
                    for lbl in classes_order:
                        metrics_per_rep[f'roc_{lbl}'] = []
                metrics_per_rep['roc_micro'] += [roc_auc_score(yte, proba, multi_class='ovr', average='micro')]
                metrics_per_rep['roc_macro'] += [roc_auc_score(yte, proba, multi_class='ovr', average='macro')]
                yte_bin = label_binarize(yte, classes=classes_order)
                if yte_bin.ndim == 2 and yte_bin.shape[1] == 1 and proba.shape[1] == 2:
                    yte_bin = np.hstack([1 - yte_bin, yte_bin])
                for j, lbl in enumerate(classes_order):
                    yj = yte_bin[:, j]
                    auc_c = roc_auc_score(yj, proba[:, j]) if 0 < yj.sum() < yj.size else np.nan
                    metrics_per_rep[f'roc_{lbl}'] += [auc_c]

        if 'pr' in metrics:
            classes_order = np.arange(n_classes)
            if 'pr_micro' not in metrics_per_rep:
                metrics_per_rep['pr_micro'] = []
                metrics_per_rep['pr_macro'] = []
                for lbl in classes_order:
                    metrics_per_rep[f'pr_{lbl}'] = []

            yte_bin = label_binarize(yte, classes=classes_order)
            if yte_bin.ndim == 2 and yte_bin.shape[1] == 1 and proba.shape[1] == 2:
                yte_bin = np.hstack([1 - yte_bin, yte_bin])

            metrics_per_rep['pr_micro'] += [average_precision_score(yte_bin, proba, average='micro')]
            metrics_per_rep['pr_macro'] += [average_precision_score(yte_bin, proba, average='macro')]

            for j, lbl in enumerate(classes_order):
                yj = yte_bin[:, j]
                ap_j = average_precision_score(yj, proba[:, j]) if yj.sum() > 0 else np.nan
                metrics_per_rep[f'pr_{lbl}'] += [ap_j]

        if plots:
            if n_classes == 2:
                fpr, tpr, _ = roc_curve(yte, proba[:, 1])
                rec, prec, _ = precision_recall_curve(yte, proba[:, 1])
            else:
                classes_order = np.arange(n_classes)
                yte_bin = label_binarize(yte, classes=classes_order)
                fpr, tpr, _ = roc_curve(yte_bin.ravel(), proba.ravel())
                rec, prec, _ = precision_recall_curve(yte_bin.ravel(), proba.ravel())
            metrics_per_rep['fpr'] += [fpr]
            metrics_per_rep['tpr'] += [tpr]
            metrics_per_rep['precisions'] += [prec]
            metrics_per_rep['recalls'] += [rec]

    # --- AGGREGATE METRICS AND COMPUTE CI AT 95% ---
    combined_metrics = {**metrics_per_rep}
    if 'shap' in metrics_per_split:
        combined_metrics['shap'] = metrics_per_split['shap']
    if 'shap_rank' in metrics_per_split:
        combined_metrics['shap_rank'] = metrics_per_split['shap_rank']

    if 'roc_micro' in combined_metrics or 'roc_macro' in combined_metrics:
        combined_metrics.pop('roc', None)
    if 'pr_micro' in combined_metrics or 'pr_macro' in combined_metrics:
        combined_metrics.pop('pr', None)

    display_aggregate = pd.DataFrame()
    metrics_aggregate = {m: (0., 0., 0.) for m in metrics}

    for m in combined_metrics:
        if m in ['precisions', 'recalls', 'tpr', 'fpr']:
            continue
        if 'shap' in m:
            metrics_aggregate[m] = aggregate_SHAP_CV(cfg, combined_metrics[m], ascending=m == 'shap_rank')
        else:
            mean, (ci_lo, ci_hi) = bootstrap_ci(combined_metrics[m], alpha=0.05, rng=cfg.random_state)
            metrics_aggregate[m] = (mean, ci_lo, ci_hi)
            if plots:
                display_aggregate[m.upper()] = [np.round(mean, 3), np.round(ci_lo, 3), np.round(ci_hi, 3)]

    if plots and not display_aggregate.empty:
        display_aggregate.index = ['mean', 'ci_lo', 'ci_hi']
        print(display_aggregate.transpose())

    if 'roc_micro' in metrics_aggregate or 'roc_macro' in metrics_aggregate:
        metrics_aggregate.pop('roc', None)
    if 'pr_micro' in combined_metrics or 'pr_macro' in metrics_aggregate:
        metrics_aggregate.pop('pr', None)

    if plots:
        sns.set_style('whitegrid')
        fig, axs = plt.subplots(figsize=(5, 5))
        axs.grid(axis='x', alpha=0.)
        axs.grid(axis='y', alpha=0.)
        plot_roc_aggregated(combined_metrics['fpr'], combined_metrics['tpr'],
                            title="",
                            figax=(fig, axs))

        if 'roc' in metrics_aggregate:
            mean_roc, ci_lo_roc, ci_hi_roc = metrics_aggregate['roc']
        elif 'roc_micro' in metrics_aggregate:
            mean_roc, ci_lo_roc, ci_hi_roc = metrics_aggregate['roc_micro']
        sensitivity, specificity = get_youden_j(combined_metrics['fpr'], combined_metrics['tpr'])
        axs.text(
            0.95, 0.05,
            f"AUC = {mean_roc * 100:.1f}%\n(95% CI: {ci_lo_roc * 100:.1f}%-{ci_hi_roc * 100:.1f}%)\n"
            f"Sensitivity: {sensitivity * 100:.1f}\nSpecificity: {specificity * 100:.1f}",
            fontsize=10,
            transform=axs.transAxes,
            ha='right', va='bottom',
            bbox=dict(facecolor='white', alpha=0.8, pad=4, edgecolor='lightsteelblue')
        )

        plt.savefig(
            cfg.artifacts_dir + f'/{cfg.model}_ROC_{cfg.oversample}_x{cfg.oversample_multiplier}_{cfg.transform}_{cfg.cv_repeats}_{data_fp}_f{len(counts.columns) + len(covariates.columns)}.pdf')

    if 'shap' in metrics_aggregate:
        metrics_aggregate['signed_shap'] = mean_shaps_df
        metrics_aggregate['data_signed_shap'] = mean_data_df
    metrics_aggregate['predictions'] = pd.DataFrame(all_pred_rows)
    return metrics_aggregate