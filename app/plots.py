"""Matplotlib figures for live training curves and the paper's 20-seed results."""

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from scipy import stats

from asd_model.paper_analysis import (
    CONDITION_COLORS,
    CONDITION_LABELS,
    CONDITION_ORDER,
    IMAGE_SET_LABELS,
    LN4,
    per_run_table,
)

FIGURE_FACE = "#FBFBF9"


def _style_axes(ax):
    ax.set_facecolor(FIGURE_FACE)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=8)
    ax.grid(True, axis="y", color="#E4E7EB", lw=0.6)


def _line_style(condition, highlight):
    """Return (line width, alpha) so the highlighted condition stands out."""
    if highlight is None:
        return 2.0, 1.0
    return (3.2, 1.0) if condition == highlight else (1.3, 0.45)


def _runs_for(runs, image_set):
    return [run for run in runs if run["data"] == image_set]


def plot_live_loss_curves(results):
    """Return a figure with training and held-out loss per session, one line per live condition."""
    fig = Figure(figsize=(9.2, 3.6), facecolor=FIGURE_FACE)
    axes = fig.subplots(1, 2, sharey=True)
    for ax, key, name in zip(axes, ("train_loss", "val_loss"), ("Training loss", "Held-out loss")):
        _style_axes(ax)
        for condition in CONDITION_ORDER:
            if condition in results:
                curve = results[condition][key]
                ax.plot(
                    np.arange(1, len(curve) + 1),
                    curve,
                    color=CONDITION_COLORS[condition],
                    label=CONDITION_LABELS[condition],
                    lw=2,
                )
        if "current" in results:
            curve = results["current"][key]
            ax.plot(np.arange(1, len(curve) + 1), curve, color="#1F4E79", label="Current settings", lw=2.2)
        ax.axhline(LN4, color="k", lw=0.8, ls=":", label="Chance (ln 4)")
        ax.set_title(name, fontsize=11)
        ax.set_xlabel("training session")
    axes[0].set_ylabel("cross-entropy")
    axes[0].legend(loc="upper right", fontsize=8, frameon=False)
    fig.tight_layout()
    return fig


def plot_live_comparison_grid(results):
    """Return a 2x2 figure of training-loss curves, one panel per paper condition."""
    fig = Figure(figsize=(9.2, 5.6), facecolor=FIGURE_FACE)
    axes = fig.subplots(2, 2, sharex=True, sharey=True)
    for ax, condition in zip(axes.ravel(), CONDITION_ORDER):
        _style_axes(ax)
        if condition in results:
            curve = results[condition]["train_loss"]
            ax.plot(np.arange(1, len(curve) + 1), curve, color=CONDITION_COLORS[condition], lw=2)
        ax.axhline(LN4, color="k", lw=0.8, ls=":")
        ax.set_title(CONDITION_LABELS[condition], fontsize=10)
    axes[1, 0].set_xlabel("training session")
    axes[1, 1].set_xlabel("training session")
    axes[0, 0].set_ylabel("training loss")
    axes[1, 0].set_ylabel("training loss")
    fig.tight_layout()
    return fig


def plot_paper_loss_curves(runs, image_set, highlight=None):
    """Return a figure with the mean training and held-out loss (95% interval over seeds) for one image set.

    Parameters
    ----------
    runs : list of dict
        Bundled runs from ``reproduce_data/``.
    image_set : str
        ``"cifar3"`` or ``"original"``.
    highlight : str, optional
        Condition name drawn thicker than the others.
    """
    selected = _runs_for(runs, image_set)
    fig = Figure(figsize=(9.2, 3.7), facecolor=FIGURE_FACE)
    axes = fig.subplots(1, 2, sharey=True)
    for ax, key, name in zip(axes, ("train_loss", "val_loss"), ("Training loss", "Held-out loss")):
        _style_axes(ax)
        for condition in CONDITION_ORDER:
            curves = np.array([run[key] for run in selected if run["cond"] == condition])
            if len(curves) == 0:
                continue
            mean = curves.mean(0)
            sessions = np.arange(1, curves.shape[1] + 1)
            width, alpha = _line_style(condition, highlight)
            ax.plot(
                sessions,
                mean,
                color=CONDITION_COLORS[condition],
                label=CONDITION_LABELS[condition],
                lw=width,
                alpha=alpha,
            )
            if len(curves) > 1:
                half_width = stats.t.ppf(0.975, len(curves) - 1) * curves.std(0, ddof=1) / np.sqrt(len(curves))
                ax.fill_between(
                    sessions,
                    mean - half_width,
                    mean + half_width,
                    color=CONDITION_COLORS[condition],
                    alpha=0.15 * alpha,
                )
        ax.axhline(LN4, color="k", lw=0.8, ls=":")
        ax.set_title(f"{name} ({IMAGE_SET_LABELS.get(image_set, image_set)})", fontsize=11)
        ax.set_xlabel("training session")
    axes[0].set_ylabel("cross-entropy")
    axes[0].legend(loc="upper right", fontsize=8, frameon=False)
    fig.tight_layout()
    return fig


def plot_paper_sessions_to_criterion(runs, image_set, highlight=None):
    """Return a figure with the fraction of networks that reached the chance-level loss by each session."""
    selected = _runs_for(runs, image_set)
    per_run = per_run_table(selected)
    n_sessions = max(run["sessions"] for run in selected)
    fig = Figure(figsize=(6.0, 3.5), facecolor=FIGURE_FACE)
    ax = fig.subplots()
    _style_axes(ax)
    session_axis = np.arange(0, n_sessions + 1)
    for condition in CONDITION_ORDER:
        first_sessions = per_run[per_run.cond == condition].ept_abs.values
        if len(first_sessions) == 0:
            continue
        fraction = np.array([(first_sessions <= session).mean() for session in session_axis])
        median = np.median(first_sessions)
        label = (
            f"{CONDITION_LABELS[condition]}: {median:g}"
            if median <= n_sessions
            else f"{CONDITION_LABELS[condition]}: not reached"
        )
        width, alpha = _line_style(condition, highlight)
        ax.step(
            session_axis, fraction, where="post", color=CONDITION_COLORS[condition], lw=width, alpha=alpha, label=label
        )
    ax.set_xlabel("training session")
    ax.set_ylabel("fraction reaching chance-level loss")
    ax.set_ylim(-0.02, 1.02)
    ax.legend(loc="lower right", title="median session", fontsize=8, frameon=False)
    fig.tight_layout()
    return fig


def plot_observed_vs_additive(estimates, ylabel):
    """Return a figure of condition means, the additive prediction, and 95% bootstrap intervals.

    Parameters
    ----------
    estimates : dict
        Output of ``paper_analysis.observed_vs_additive``.
    ylabel : str
        Axis label for the measure being compared.
    """
    order = [*CONDITION_ORDER, "additive"]
    labels = {**CONDITION_LABELS, "additive": "Additive"}
    colors = {**CONDITION_COLORS, "additive": "#7F8C8D"}
    fig = Figure(figsize=(6.2, 3.5), facecolor=FIGURE_FACE)
    ax = fig.subplots()
    _style_axes(ax)
    xs = np.arange(len(order))
    for x, name in zip(xs, order):
        mean, low, high = estimates[name]
        ax.errorbar(
            x,
            mean,
            yerr=[[mean - low], [high - mean]],
            fmt="o" if name != "additive" else "D",
            color=colors[name],
            markersize=7 if name != "additive" else 6,
            markerfacecolor="white" if name == "additive" else colors[name],
            capsize=3,
            lw=1.4,
        )
    ax.set_xticks(xs)
    ax.set_xticklabels([labels[name] for name in order])
    ax.set_ylabel(ylabel)
    fig.tight_layout()
    return fig


def paper_summary_table(runs, image_set):
    """Return mean AUC, final loss, median sessions to chance-level loss and held-out accuracy per condition."""
    per_run = per_run_table(_runs_for(runs, image_set))
    n_sessions = max(run["sessions"] for run in _runs_for(runs, image_set))
    rows = []
    for condition in CONDITION_ORDER:
        subset = per_run[per_run.cond == condition]
        if subset.empty:
            continue
        median = float(np.median(subset.ept_abs))
        rows.append(
            {
                "Condition": CONDITION_LABELS[condition],
                "Networks": len(subset),
                "AUC (train loss)": round(float(subset.auc.mean()), 3),
                "Final train loss": round(float(subset.final_loss.mean()), 3),
                "Sessions to chance loss (median)": f"{median:g}" if median <= n_sessions else "not reached",
                "Held-out accuracy (%)": round(float(subset.final_val_acc.mean()), 1),
            }
        )
    return pd.DataFrame(rows)


def live_metrics_table(results):
    """Return a table of AUC, final training loss and final held-out accuracy for the live conditions."""
    from app.data import area_under_training_loss

    rows = []
    for condition in CONDITION_ORDER:
        if condition in results:
            result = results[condition]
            criterion = result.get("sessions_to_criterion")
            rows.append(
                {
                    "Condition": CONDITION_LABELS[condition],
                    "Layer sizes": ", ".join(str(size) for size in result["layer_sizes"]),
                    "AUC (train loss)": round(area_under_training_loss(result["train_loss"]), 2),
                    "Final train loss": round(result["final_train_loss"], 3),
                    "Held-out loss": round(result["final_val_loss"], 3),
                    "Held-out accuracy (%)": round(result["final_val_acc"], 1),
                    "Sessions to ln 4": criterion if criterion is not None else "not reached",
                    "Seconds": round(result["seconds"], 1),
                }
            )
    return pd.DataFrame(rows)
