# ---------------
# Parameters for the experiments
# ---------------

import argparse

parser = argparse.ArgumentParser(description='Arguments for Suivitheque training experiments.')
parser.add_argument('-r', '--repeats', type=int, default=20, help='Number of CV repeats for model training.')
parser.add_argument('-c', '--covariates', type=bool, default=True, help='Select covariates usage.')
parser.add_argument('-t', '--times', type=str, default="12_24", help='Labelling times in month')
parser.add_argument('-o', '--oversampler', type=float, default=3., help='Oversampling multiplication factor.')
parser.add_argument('-a', '--augmentation', type=str, default='taxapln', help='Oversampling method: taxapln or phylomix.')
parser.add_argument('-m', '--model', type=str, default='none', help='Model to use: rf, gbc, logreg, hgbc, miostone, corn_miostone.')
parser.add_argument('-p', '--preprocessing', type=str, default='clr', help='Preprocessing type: clr, taxapln')
parser.add_argument('-s', '--strategy', type=str, default='balanced', help='Use balanced oversampling or all')
parser.add_argument('-l', '--level', type=str, default='t', help='Taxonomic aggregation level: p, c, o, f, g, s, t')
parser.add_argument('--rank', type=bool, default=False, help='Perform ranking of features across all classifiers.')
parser.add_argument('--skip', type=int, default=0, help='Skip CV experiments.')
parser.add_argument('-f', '--features', type=int, default=-1, help='Number of features to keep from SHAP importance (precomputed, available in SHAP.csv).')
parser.add_argument('-sf', '--shapfile', type=str, default="SHAP", help='SHAP file to use for feature selection (precomputed, available in SHAP.csv or SHAP_vanilla.csv).')
parser.add_argument('-select', type=int, default=0, help='Number of features to select before training in a nested CV scheme')
parser.add_argument('-covonly', type=int, default=0, help='Whether to use covariates only 1, or filter them out -1, or mixed 0')
args = parser.parse_args()
config = vars(args)

sub_case = 'remission'
oversampler = config['augmentation']
use_covariates = config['covariates'] * (oversampler != 'phylomix')
seed = 42
prognosis = [int(t) for t in config['times'].split('_')] if '_' in config['times'] else [int(config['times'])]

n_folds = 5
n_repeats = config['repeats']
skips = config['skip']
taxonomic_level = config['level']
preprocessing = config['preprocessing']
oversample_multiplier = config['oversampler']
model = config['model']
balanced_oversampler = True if config['strategy'] == 'balanced' else False
n_features = config['features']
shap_file_name = config['shapfile']
metricsfolder_path = 'metrics' if 'vanilla' not in shap_file_name else 'metrics_vanilla'
select_features = config['select']
cov_only = config['covonly']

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
metadata = dataloader.metadata('./source/data', study=f"Suivitheque/{sub_case}")
counts = dataloader.get_study(
    directory='./source/data',
    study=f'Suivitheque/{sub_case}',
    taxonomic_levels=('p', 't'),
    prevalence=0.04,
    total_reads=150_000,
)
# Uniformization of available patients
patient_ids = metadata.index.intersection(counts.index, sort=False) #list(set(metadata.index) & set(counts.index))

metadata = metadata.loc[patient_ids]
counts = counts.loc[patient_ids]

time_label = 'Time_to_event'
times = metadata[time_label]
counts = counts.loc[times.index]
assert(times.index.all() == times.index.all())

if use_covariates:
    print('SIMULATIONS WILL RUN WITH COVARIATES')
else:
    print('SIMULATIONS WILL NOT RUN COVARIATES')

covariates = metadata[['disease', 'resect_ileocaecal', 'anast_ileorec',
                           'anast_ileoana', 'age', 'sex', 'smoker', 'Biologics',
                           'Antibiotics_inf_1month', 'Conventional', 'PSC', 'PPI',
                           'diagcum_Montreal_loc']].loc[times.dropna().index]
# Replace unknown smokers by a specific category, said unknown
covariates['smoker'] = covariates['smoker'].apply(lambda x: 1. if x == 'yes' else 0.)
# Remove columns where we have NaN
covariates = covariates.dropna(axis=1)
covariates['disease'] = covariates['disease'].apply(lambda x: 1. if x == 'CD' else 0.)
covariates['sex'] = covariates['sex'].apply(lambda x: 1. if x == 'male' else 0.)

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
for i in range(len(month_intervals)-1):
    k = str(i) + '_'
    ind = labels[labels.str.contains(k)].index
    f = flare.loc[ind]
    if len(f[f == 0]) != 0:
        print("WARNING", str(np.unique(labels[labels.str.contains(k)])[0]) + ' contains ' + str(len(f[f == 0])) + ' censored samples and is not the remission interval.')
        labels = labels.drop(index=f[f == 0].index)
filtered_counts = counts.loc[labels.index]
filtered_covariates = covariates.loc[labels.index]

if n_features > 0:
    selected_species = pd.read_csv(f'./{shap_file_name}.csv', index_col=0).head(n_features)['feature'].apply(lambda x: x.split('|')[-1]).tolist()
    columns = counts.columns
    for col in columns:
        match = False
        for s in selected_species:
            if s in col:
                match = True
                break
        if not match:
            filtered_counts = filtered_counts.drop(columns=col)
    filtered_covariates = filtered_covariates[['age']]
    print(f'Using top {n_features} features from {shap_file_name}.csv importance: {selected_species}')

# ---------------
# Training the models
# ---------------

import os
import random
from source.utils import Config, run_classification_repeated_cv

os.makedirs('pic', exist_ok=True)
os.makedirs('metrics', exist_ok=True)
if not config['rank']:

    cfg = Config()
    cfg.random_state = seed
    cfg.artifacts_dir = f"artifacts_{sub_case}_{artifact_name}"

    cfg.model = model
    cfg.aggregate_level = taxonomic_level
    taxonomic_level_str = '' if taxonomic_level == 't' else f'_agg_{taxonomic_level}'
    cfg.transform = preprocessing
    cfg.use_covariates = use_covariates

    cfg.cv_folds = n_folds
    cfg.cv_repeats = n_repeats
    
    cfg.oversample = oversampler
    cfg.balanced_oversampler = balanced_oversampler
    if cov_only == 1:
        cfg.oversample_multiplier = -1.0 if cfg.oversample_multiplier >= 0 else cfg.oversample_multiplier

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
    print('  * CV repeats:', cfg.cv_repeats)
    print('  * Sampling strategy:', sampling_strategy)
    print('  * Using covariates ('+ str(bool(use_covariates)) + '):', ', '.join(list(filtered_covariates.columns)))
    print('  * Select features:', select_features)
    print('  * Cov only mode:', cov_only)
    print('  * Skipping:', skips)
    print('  * Artifacts directory:', cfg.artifacts_dir)

    os.makedirs(cfg.artifacts_dir, exist_ok=True)
    np.random.seed(cfg.random_state)
    random.seed(cfg.random_state)
    torch.manual_seed(cfg.random_state)
    mc_eval = 10

    plots = use_covariates
    metrics_list = ['roc', 'pr']
    if plots:
        metrics_list += ['shap']
    # It's fine to put covariates, or filtered covariates is the same here (check precode function)
    metrics = run_classification_repeated_cv(cfg, filtered_counts, labels, covariates=filtered_covariates, mc_eval=mc_eval, metrics=metrics_list, plots=plots, skip=skips, select_features=select_features, cov_only=cov_only)

    df_metrics = pd.DataFrame()
    for m in metrics.keys():
        if 'roc' in m or 'pr_' in m or 'sensitivity' in m or 'specificity' in m:
            df_metrics[m] = metrics[m]
    df_metrics.index = ['mean', 'ci_lo', 'ci_hi']
    metrics_path = f'{metricsfolder_path}/{cfg.model}{taxonomic_level_str}_{"-".join(list(labels.unique()))}_metrics_{cfg.oversample}_x{cfg.oversample_multiplier}_{cfg.transform}_{cfg.cv_repeats}_cov{use_covariates}_onlymode{cov_only}_select{select_features}.csv'
    df_metrics.to_csv(metrics_path, index=True)
    metrics['predictions'].to_csv(metrics_path[:-4] + '_predictions.csv', index=True)
    print(f'Metrics saved to {metrics_path}')

    if plots and select_features <= 0 and cov_only >= 0:
        print('Preparing plots...')
        shap = metrics['shap']
        shap_rank = metrics['shap_rank']
        if cfg.model == 'miostone':
            shap = shap['s']
        shap.to_csv(f'{metricsfolder_path}/{cfg.model}{taxonomic_level_str}_{"-".join(list(labels.unique()))}_shap_{cfg.oversample}_x{cfg.oversample_multiplier}_{cfg.transform}_{cfg.cv_repeats}_cov{use_covariates}_onlymode{cov_only}_select{select_features}.csv', index=True)
        shap_rank.to_csv(f'{metricsfolder_path}/{cfg.model}{taxonomic_level_str}_{"-".join(list(labels.unique()))}_rank_{cfg.oversample}_x{cfg.oversample_multiplier}_{cfg.transform}_{cfg.cv_repeats}_cov{use_covariates}_onlymode{cov_only}_select{select_features}.csv', index=True)
        metrics['signed_shap'].to_csv(
            f'{metricsfolder_path}/{cfg.model}{taxonomic_level_str}_{"-".join(list(labels.unique()))}_signed_shap_{cfg.oversample}_x{cfg.oversample_multiplier}_{cfg.transform}_{cfg.cv_repeats}_cov{use_covariates}_onlymode{cov_only}_select{select_features}.csv',
            index=True
        )
        metrics['data_signed_shap'].to_csv(
            f'{metricsfolder_path}/{cfg.model}{taxonomic_level_str}_{"-".join(list(labels.unique()))}_data_signed_shap_{cfg.oversample}_x{cfg.oversample_multiplier}_{cfg.transform}_{cfg.cv_repeats}_cov{use_covariates}_onlymode{cov_only}_select{select_features}.csv',
            index=True
        )

        print('Covariates ranking:')
        print(metrics['shap'].set_index('feature')['mean_abs_shap'].rank(ascending=False).loc[filtered_covariates.columns].sort_values())