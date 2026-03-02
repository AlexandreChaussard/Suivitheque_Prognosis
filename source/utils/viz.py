from typing import Tuple

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
import matplotlib as mpl
import numpy as np
import seaborn as sns

plt.rcParams["figure.dpi"] = 120
plt.rcParams["figure.figsize"] = (6, 4)

from sklearn.utils import check_random_state


def bootstrap_ci(values, n_boot=2000, alpha=0.05, rng=None) -> Tuple[float, Tuple[float,float]]:
    values = np.asarray(values, dtype=float)
    rng = check_random_state(rng)
    n = len(values)
    boots = []
    for _ in range(n_boot):
        sample = rng.choice(values, size=n, replace=True)
        boots.append(sample.mean())
    lo, hi = np.percentile(boots, [100*alpha, 100*(1-alpha)])
    return values.mean(), (lo, hi)


def aggregate_curves(fprs, tprs, n_points: int = 101):
    grid = np.linspace(0, 1, n_points)
    tprs_interp = []
    for fpr, tpr in zip(fprs, tprs):
        tprs_interp.append(np.interp(grid, fpr, tpr))
    tprs_interp = np.vstack(tprs_interp)
    mean = tprs_interp.mean(axis=0)
    lo = np.percentile(tprs_interp, 5, axis=0)
    hi = np.percentile(tprs_interp, 95, axis=0)
    return grid, mean, lo, hi


def aggregate_pr_curves(recalls, precisions, n_points: int = 101):
    grid = np.linspace(0, 1, n_points)
    prec_interp = []
    for r, p in zip(recalls, precisions):
        # Convention : trier le rappel en ordre croissant
        order = np.argsort(r)
        r_sorted, p_sorted = r[order], p[order]
        # Pour chaque point du grid, prendre la précision maximale pour recall >= grid (interpolation par paliers)
        interp = np.zeros_like(grid)
        for i, g in enumerate(grid):
            mask = r_sorted >= g
            interp[i] = np.max(p_sorted[mask]) if np.any(mask) else 0.0
        prec_interp.append(interp)
    prec_interp = np.vstack(prec_interp)
    mean = prec_interp.mean(axis=0)
    lo = np.percentile(prec_interp, 5, axis=0)
    hi = np.percentile(prec_interp, 95, axis=0)
    return grid, mean, lo, hi


def plot_roc_aggregated(fprs, tprs, title="ROC (mean ± 95% CI)", figax=None, legend=False):
    sns.set_style('whitegrid')
    f, m, lo, hi = aggregate_curves(fprs, tprs)
    if figax is None:
        fig = plt.figure()
        plt.plot(f, m, label="mean ROC", color='royalblue')
        plt.fill_between(f, lo, hi, alpha=0.2, label="95% CI", color='cornflowerblue')
        plt.plot([0,1], [0,1], linestyle='--', lw=1, color='k', alpha=0.7)
        plt.xlabel("False Positive Rate (1 - Specificity)")
        plt.ylabel("True Positive Rate (Sensitivity)")
        plt.title(title)
        plt.legend()
        plt.show()
    else:
        fig, ax = figax
        ax.plot(f, m, label="mean ROC", color='royalblue')
        # Plot the starting point at (0, m[0])
        ax.plot([0, 0], [0, m[0]], color='royalblue')
        ax.fill_between(f, lo, hi, alpha=0.2, label="95% CI", color='cornflowerblue')
        ax.plot([0,1], [0,1], linestyle='--', lw=1, color='k', alpha=0.7)
        ax.set_ylim(-0.01, 1.01)
        ax.set_xlim(-0.01, 1.01)
        ax.set_xlabel("1 - Specificity")
        ax.set_ylabel("Sensitivity")
        ax.set_title(title)
        if legend:
            ax.legend()


def get_youden_j(fprs, tprs):
    fpr_mean, tpr_mean, _, _ = aggregate_curves(fprs, tprs)
    J = tpr_mean - fpr_mean
    idx_max = np.argmax(J)
    sensitivity = tpr_mean[idx_max]
    specificity = 1.0 - fpr_mean[idx_max]
    return sensitivity, specificity

def get_fpr_at_target_tpr(fprs, tprs, target_tpr):
    fpr_mean, tpr_mean, tpr_lower, tpr_upper = aggregate_curves(fprs, tprs)
    mean_fpr_at_tpr = np.interp(target_tpr, tpr_mean, fpr_mean)
    upper_fpr_at_tpr = np.interp(target_tpr, tpr_lower, fpr_mean)
    lower_fpr_at_tpr = np.interp(target_tpr, tpr_upper, fpr_mean)

    return 1.0 - mean_fpr_at_tpr, 1.0 - upper_fpr_at_tpr, 1.0 - lower_fpr_at_tpr


def plot_pr_aggregated(recalls, precisions, title="PR (mean "+u"\u00B1"+" 95% CI)", figax=None):
    r, m, lo, hi = aggregate_pr_curves(recalls, precisions)
    if figax is not None:
        ax = figax[1]
        ax.plot(r, m, label="mean PR", color='firebrick')
        ax.fill_between(r, lo, hi, alpha=0.3, label="95% CI", color='lightcoral')
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_title(title)
        ax.legend()
        return
    plt.figure()
    plt.plot(r, m, label="mean PR", color='firebrick')
    plt.fill_between(r, lo, hi, alpha=0.3, label="95% CI", color='lightcoral')
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(title)
    plt.legend()
    plt.show()


def plot_shap(shap_df, title=None, max_display=50, taxonomic_level=1):
    shap_display = shap_df.sort_values(by='mean_abs_shap', ascending=False).iloc[:max_display].copy()

    labels = shap_display['feature'].apply(
        lambda s: " | ".join(list(s.split('|')[-taxonomic_level:])) if '|' in s else s)
    means = shap_display['mean_abs_shap'].to_numpy()
    ci_lo = shap_display['ci_lo'].to_numpy()
    ci_hi = shap_display['ci_hi'].to_numpy()
    ci_w = ci_hi - ci_lo

    y = np.arange(len(labels))

    cmap = LinearSegmentedColormap.from_list(
        "eb_mag_red",
        ["#39F1F7", "#F739E7", "#F76539"]
    )
    norm = Normalize(vmin=means.min(), vmax=means.max())
    colors = cmap(norm(means))

    fig, axs = plt.subplots(figsize=(12, max(5, 0.22 * len(labels) + 1)))
    bars = axs.barh(y, means, color=colors, edgecolor='white', linewidth=0.5, alpha=0.95)
    for i in range(len(y)):
        lo = means[i] - ci_lo[i]
        hi = ci_hi[i] - means[i]
        axs.errorbar(
            x=means[i], y=y[i],
            xerr=[[lo], [hi]],
            fmt='none',
            ecolor='k',
            elinewidth=1.3,
            capsize=3,
            capthick=1.3,
            alpha=0.2
        )

    axs.set_yticks(y)
    axs.set_yticklabels(labels, fontsize=9)
    axs.invert_yaxis()  # highest-importance at top
    title = title if title is not None else f'Top {max_display} features by mean |SHAP| with 95% CI'
    axs.set_title(title, fontsize=13, pad=10)
    axs.grid(axis='x', alpha=0.25)
    axs.margins(x=0.02)

    sm = mpl.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=axs, pad=0.01)
    cbar.set_label('Mean |SHAP|', rotation=90)

def plot_rank(rank_df, title=None, max_display=50, taxonomic_level=1, figsize_x=12, ax=None, bar=True):
    """
    Plot the top-N features by mean rank (lower is better).
    Expects columns: ['feature', 'mean_rank', 'min_rank', 'max_rank'].
    Bars show mean rank; error bars span [min_rank, max_rank].

    Parameters
    ----------
    rank_df : pd.DataFrame
        Must contain columns: 'feature', 'mean_rank', 'min_rank', 'max_rank'.
    title : str or None
    max_display : int
    """

    rank_display = (rank_df
                    .sort_values(by='mean_rank', ascending=True)
                    .iloc[:max_display]
                    .copy())

    labels = rank_display['feature'].apply(lambda s: " | ".join(list(s.split('|')[-taxonomic_level:])) if '|' in s else s)
    mean_r = rank_display['mean_rank'].to_numpy(dtype=float)
    min_r  = rank_display['min_rank'].to_numpy(dtype=float)
    max_r  = rank_display['max_rank'].to_numpy(dtype=float)
    y = np.arange(len(labels))

    cmap = LinearSegmentedColormap.from_list(
        "eb_mag_red",
        ["#F76539", "#F739E7", "#39F1F7"]  # red -> magenta -> electric blue
    )
    vmin = np.nanmin(mean_r) if np.isfinite(np.nanmin(mean_r)) else 0.0
    vmax = np.nanmax(mean_r) if np.isfinite(np.nanmax(mean_r)) else 1.0
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax - vmin < 1e-12:
        vmin, vmax = 0.0, 1.0
    norm = Normalize(vmin=vmin, vmax=vmax)
    colors = cmap(norm(mean_r))

    if ax is None:
        fig, axs = plt.subplots(figsize=(figsize_x, max(5, 0.22 * len(labels) + 1)))
    else:
        axs = ax

    bars = axs.barh(y, mean_r, color=colors, edgecolor='white', linewidth=0.5, alpha=0.95)
    xerr_lo = np.clip(mean_r - min_r, 0, None)
    xerr_hi = np.clip(max_r - mean_r, 0, None)
    axs.errorbar(
        x=mean_r, y=y,
        xerr=[xerr_lo, xerr_hi],
        fmt='none',
        ecolor='k',
        elinewidth=1.3,
        capsize=3,
        capthick=1.3,
        alpha=0.2
    )
    axs.set_yticks(y)
    axs.set_yticklabels(labels, fontsize=9)
    axs.invert_yaxis()
    axs.grid(axis='x', alpha=0.25)
    axs.grid(axis='y', alpha=0.)
    axs.margins(x=0.02)
    title = title if title is not None else f'Top {len(labels)} features by mean rank'
    axs.set_title(title, fontsize=13, pad=10)

    if bar:
        sm = mpl.cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        cbar = plt.colorbar(sm, ax=axs, pad=0.01)
        cbar.set_label('Mean rank', rotation=90)
        cbar.ax.invert_yaxis()
