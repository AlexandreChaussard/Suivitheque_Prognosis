# ---------------
# Parameters for the experiments
# ---------------

import argparse

parser = argparse.ArgumentParser(description='Arguments for Suivitheque external validation.')
parser.add_argument('-t', '--times', type=str, default="12_24", help='Labelling times in month')
parser.add_argument('-o', '--oversampler', type=float, default=3., help='Oversampling multiplication factor.')
parser.add_argument('-a', '--augmentation', type=str, default='taxapln', help='Oversampling method: taxapln or phylomix.')
parser.add_argument('-m', '--model', type=str, default='none', help='Model to use: rf, gbc, logreg, hgbc, miostone, corn_miostone.')
parser.add_argument('-p', '--preprocessing', type=str, default='clr', help='Preprocessing type: clr, taxapln')
parser.add_argument('-s', '--strategy', type=str, default='balanced', help='Use balanced oversampling or all')
parser.add_argument('-l', '--level', type=str, default='s', help='Taxonomic aggregation level: p, c, o, f, g, s')
parser.add_argument('-f', '--features', type=int, default=-1, help='Number of features to keep from SHAP importance (precomputed, available in SHAP.csv).')
parser.add_argument('-sf', '--shapfile', type=str, default="SHAP", help='SHAP file to use for feature selection (precomputed, available in SHAP.csv or SHAP_vanilla.csv).')
parser.add_argument('-nboot', type=int, default=2000, help='Number of resamples of the test set.')
parser.add_argument('-method', type=str, default='bootstrap', help='Test-set CI: bootstrap (n-out-of-n) or holdout (m-out-of-n subsampling).')
parser.add_argument('-frac', type=float, default=0.8, help='Subsample fraction per class for holdout (m = frac * n_class).')
args = parser.parse_args()
config = vars(args)

sub_case = 'relapse_validation'
oversampler = config['augmentation']
seed = 42
prognosis = [int(t) for t in config['times'].split('_')] if '_' in config['times'] else [int(config['times'])]

taxonomic_level = config['level']
preprocessing = config['preprocessing']
oversample_multiplier = config['oversampler']
model = config['model']
balanced_oversampler = True if config['strategy'] == 'balanced' else False
n_features = config['features']
shap_file_name = config['shapfile']
metricsfolder_path = 'metrics' if 'vanilla' not in shap_file_name else 'metrics_vanilla'
n_boot = config['nboot']
resampling_method = config['method']
subsample_frac = config['frac']

artifact_name = f'Suivitheque_{sub_case}_prognosis_{"-".join(map(str, prognosis))}_seed_{seed}'

# ---------------
# Loading data
# ---------------

import numpy as np
import torch
import pandas as pd

import source.data.loader as dataloader

np.random.seed(42)
torch.manual_seed(42)


def load_cohort(metadata, counts):
    """Apply the exact same patient uniformization and interval labelling as the
    training script to any cohort. Covariates are excluded here."""
    # Uniformization of available patients
    patient_ids = metadata.index.intersection(counts.index, sort=False)
    metadata = metadata.loc[patient_ids]
    counts = counts.loc[patient_ids]

    time_label = 'Time_to_event'
    times = metadata[time_label]
    counts = counts.loc[times.index]

    max_time = np.inf
    month_intervals = prognosis + [max_time]

    def interval_labeling(x):
        month_prev = 0
        for i, month in enumerate(np.array(month_intervals) * 30.5):
            if month_prev <= x < month:
                m_prev = int(month_prev / 30.5)
                m = int(month / 30.5) if month != np.inf else "+∞"
                # zero-pad i so lexical order == numeric order
                return f"{i}_[{m_prev}, {m}["
            month_prev = month
        return None

    flare = metadata['Flare.1_Remission.0_Follow.up']
    labels = times.dropna().apply(interval_labeling)
    for i in range(len(month_intervals) - 1):
        k = str(i) + '_'
        ind = labels[labels.str.contains(k)].index
        f = flare.loc[ind]
        if len(f[f == 0]) != 0:
            print("WARNING", str(np.unique(labels[labels.str.contains(k)])[0]) + ' contains ' + str(len(f[f == 0])) + ' censored samples and is not the remission interval.')
            labels = labels.drop(index=f[f == 0].index)
    filtered_counts = counts.loc[labels.index]
    return filtered_counts, labels


# --- TRAINING COHORT ---
metadata = dataloader.metadata('./source/data', study=f"Suivitheque/remission")
counts = dataloader.get_study(
    directory='./source/data',
    study=f'Suivitheque/remission',
    taxonomic_levels=('p', taxonomic_level),
    prevalence=0.04,
    total_reads=150_000,
)
filtered_counts, labels = load_cohort(metadata, counts)

# --- VALIDATION COHORT (same format, names already modernized) ---
test_metadata = pd.read_csv('validation/metadata.csv', index_col=0)
test_labels = test_metadata['label']
test_counts = pd.read_csv('validation/counts.csv', index_col=0)

# Align training taxa columns onto test counts
filtered_counts = filtered_counts[test_counts.columns]

# ---------------
# Train + external validation
# ---------------

import os
import random
from source.utils import Config
from source.utils.validation import train_and_validate

os.makedirs('pic', exist_ok=True)
os.makedirs(metricsfolder_path, exist_ok=True)

cfg = Config()
cfg.random_state = seed
cfg.artifacts_dir = f"artifacts_{sub_case}_{artifact_name}"

cfg.model = model
cfg.aggregate_level = taxonomic_level
taxonomic_level_str = '' if taxonomic_level == 's' else f'_agg_{taxonomic_level}'
cfg.transform = preprocessing

cfg.oversample = oversampler
cfg.balanced_oversampler = balanced_oversampler

cfg.covariates = []  # no covariates in this experiment, but keep the option available for the validation script

if oversample_multiplier > 1.0:
    cfg.oversample_multiplier = oversample_multiplier
    sampling_strategy = str(oversample_multiplier) + ' x Oversampling'
elif oversample_multiplier >= 0.0:
    cfg.undersample = True
    cfg.oversample_multiplier = oversample_multiplier
    sampling_strategy = 'Undersampling'
elif oversample_multiplier >= -1.0:
    cfg.undersample = False
    cfg.oversample_multiplier = oversample_multiplier
    sampling_strategy = 'Imbalanced'
else:
    cfg.undersample = False
    cfg.oversample_multiplier = oversample_multiplier
    sampling_strategy = 'Weighted'
    cfg.rf_params['class_weight'] = 'balanced'
    cfg.logreg_params['class_weight'] = 'balanced'
    cfg.lightgbm_params['class_weight'] = 'balanced'

sampling_strategy += ' - ' + cfg.oversample

print('Experiment configuration:')
print('  * Model:', cfg.model)
print('  * Taxonomic aggregation level:', cfg.aggregate_level)
print('  * Prognosis times (months):', ', '.join(list(labels.unique())))
print('  * Preprocessing:', cfg.transform)
print('  * Sampling strategy:', sampling_strategy)
print('  * Top-K SHAP features:', n_features)
print('  * Bootstrap resamples:', n_boot)
print('  * Resampling:', resampling_method, ('(frac=%.2f)' % subsample_frac) if resampling_method == 'holdout' else '')
print('  * Train samples:', len(filtered_counts), '| Test samples:', len(test_counts))
print('  * Artifacts directory:', cfg.artifacts_dir)

os.makedirs(cfg.artifacts_dir, exist_ok=True)
np.random.seed(cfg.random_state)
random.seed(cfg.random_state)
torch.manual_seed(cfg.random_state)

results, proba = train_and_validate(
    cfg,
    filtered_counts, labels,
    test_counts, test_labels,
    covariates=None,
    covariates_test=None,
    shap_file=f'./{shap_file_name}.csv',
    top_k=n_features,
    n_boot=n_boot,
    cov_only=0,
    method=resampling_method,
    subsample_frac=subsample_frac,
)

# --- SAVE SCALAR METRICS (per class + macro) ---
metrics_path = f'{metricsfolder_path}/{cfg.model}{taxonomic_level_str}_{"-".join(list(labels.unique()))}_extval_{cfg.oversample}_x{cfg.oversample_multiplier}_{cfg.transform}_select{n_features}.csv'
results.to_csv(metrics_path, index=True)
print(f'Metrics saved to {metrics_path}')

# ---------------
# Plots: per-class ROC and PR curves with bootstrap bands
# ---------------

import matplotlib.pyplot as plt
from sklearn.preprocessing import label_binarize
from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score, average_precision_score

plt.rcParams["figure.dpi"] = 120

le_classes = sorted(set(labels))  # encoder order == sorted labels
n_classes = len(le_classes)
y_te = np.array([le_classes.index(v) for v in test_labels])
classes_order = np.arange(n_classes)

y_bin = label_binarize(y_te, classes=classes_order)
if y_bin.ndim == 2 and y_bin.shape[1] == 1 and proba.shape[1] == 2:
    y_bin = np.hstack([1 - y_bin, y_bin])

# Common grids for interpolating bootstrap curves onto fixed axes
fpr_grid = np.linspace(0, 1, 200)
rec_grid = np.linspace(0, 1, 200)

rng = np.random.default_rng(cfg.random_state)
idx_by_class = [np.where(y_te == c)[0] for c in classes_order]

# Resampling scheme for the curve bands, consistent with the scalar CIs above.
_replace = resampling_method == 'bootstrap'
_sizes = [len(ix) if _replace else max(1, int(round(subsample_frac * len(ix))))
          for ix in idx_by_class]
_scale = 1.0 if _replace else np.sqrt(sum(_sizes) / len(y_te))

for j, c in enumerate(classes_order):
    cname = le_classes[c]
    yj = y_bin[:, j]
    if not (0 < yj.sum() < yj.size):
        print(f'Skipping class {cname}: only one label present in test set.')
        continue

    # Point-estimate curves on the full test set
    fpr, tpr, _ = roc_curve(yj, proba[:, j])
    prec, rec, _ = precision_recall_curve(yj, proba[:, j])
    tpr_interp = np.interp(fpr_grid, fpr, tpr); tpr_interp[0] = 0.0
    prec_interp = np.interp(rec_grid, rec[::-1], prec[::-1])

    # Bootstrap/holdout curves (stratified resampling, model frozen)
    tprs, precs = [], []
    for _ in range(n_boot):
        bidx = np.concatenate([rng.choice(ix, size=s, replace=_replace)
                               for ix, s in zip(idx_by_class, _sizes)])
        ybj, pbj = y_bin[bidx, j], proba[bidx, j]
        if not (0 < ybj.sum() < ybj.size):
            continue
        f_, t_, _ = roc_curve(ybj, pbj)
        p_, r_, _ = precision_recall_curve(ybj, pbj)
        ti = np.interp(fpr_grid, f_, t_); ti[0] = 0.0
        tprs.append(ti)
        precs.append(np.interp(rec_grid, r_[::-1], p_[::-1]))
    tprs, precs = np.array(tprs), np.array(precs)
    if _replace:
        tpr_lo, tpr_hi = np.percentile(tprs, [2.5, 97.5], axis=0)
        prec_lo, prec_hi = np.percentile(precs, [2.5, 97.5], axis=0)
    else:
        # Pointwise PRW rescaling, consistent with summarize() in validation.py.
        tlo_q, thi_q = np.percentile(tprs, [2.5, 97.5], axis=0)
        plo_q, phi_q = np.percentile(precs, [2.5, 97.5], axis=0)
        tpr_lo = np.clip(tpr_interp - _scale * (thi_q - tpr_interp), 0, 1)
        tpr_hi = np.clip(tpr_interp - _scale * (tlo_q - tpr_interp), 0, 1)
        prec_lo = np.clip(prec_interp - _scale * (phi_q - prec_interp), 0, 1)
        prec_hi = np.clip(prec_interp - _scale * (plo_q - prec_interp), 0, 1)

    auc = roc_auc_score(yj, proba[:, j])
    ap = average_precision_score(yj, proba[:, j])
    auc_lo, auc_hi = results.loc[f'roc_{cname}', ['ci_lo', 'ci_hi']]
    ap_lo, ap_hi = results.loc[f'pr_{cname}', ['ci_lo', 'ci_hi']]

    # ROC
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(fpr_grid, tpr_interp, color='C0', lw=2,
            label=f'AUC = {auc:.3f} ({auc_lo:.3f}-{auc_hi:.3f})')
    ax.fill_between(fpr_grid, tpr_lo, tpr_hi, color='C0', alpha=0.2)
    ax.plot([0, 1], [0, 1], '--', color='grey', lw=1)
    ax.set_xlabel('False Positive Rate'); ax.set_ylabel('True Positive Rate')
    ax.set_title(f'ROC - class {cname}'); ax.legend(loc='lower right')
    fig.savefig(f'pic/extval_ROC_{cfg.model}_class{c}_select{n_features}.pdf', bbox_inches='tight')
    plt.close(fig)

    # PR
    prevalence = yj.mean()
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(rec_grid, prec_interp, color='C1', lw=2,
            label=f'AP = {ap:.3f} ({ap_lo:.3f}-{ap_hi:.3f})')
    ax.fill_between(rec_grid, prec_lo, prec_hi, color='C1', alpha=0.2)
    ax.axhline(prevalence, ls='--', color='grey', lw=1, label=f'Prevalence = {prevalence:.2f}')
    ax.set_xlabel('Recall'); ax.set_ylabel('Precision')
    ax.set_title(f'PR - class {cname}'); ax.legend(loc='lower left')
    fig.savefig(f'pic/extval_PR_{cfg.model}_class{c}_select{n_features}.pdf', bbox_inches='tight')
    plt.close(fig)

print('ROC/PR curves saved to pic/')
print(results.round(3))