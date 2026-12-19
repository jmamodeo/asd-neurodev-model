"""Paper-results helpers: tables drawn from the shipped 20-seed bundles and statistics files."""

import pandas as pd

from app.data import load_per_run_table, load_run_bundle, load_statistics
from asd_model.paper_analysis import CONDITION_LABELS, CONDITION_ORDER, observed_vs_additive


def runs_for_image_set(runs, image_set):
    """Return the bundled runs that belong to ``image_set``."""
    return [run for run in runs if run["data"] == image_set]


def paper_bundle(learning_rate):
    """Return shipped runs, statistics and the per-run CSV for one learning rate."""
    return {
        "runs": load_run_bundle(learning_rate),
        "statistics": load_statistics(learning_rate),
        "per_run": load_per_run_table(learning_rate),
    }


def summary_from_statistics(statistics, image_set):
    """Return a mean ± 95% CI table built from ``tables/statistics_lr*.json``."""
    dataset = statistics["datasets"][image_set]
    rows = []
    for condition in CONDITION_ORDER:
        summary = dataset["summary"][condition]
        rows.append(
            {
                "Condition": CONDITION_LABELS[condition],
                "Networks": dataset["n_per_cond"][condition],
                "AUC": f"{summary['auc']['mean']:.2f} ± {summary['auc']['ci95']:.2f}",
                "Final train loss": f"{summary['final_loss']['mean']:.2f} ± {summary['final_loss']['ci95']:.2f}",
                "Sessions to ln 4": f"{summary['ept_abs']['mean']:.1f} ± {summary['ept_abs']['ci95']:.1f}",
                "Held-out accuracy (%)": (
                    f"{summary['final_val_acc']['mean']:.1f} ± {summary['final_val_acc']['ci95']:.1f}"
                ),
                "Held-out loss": f"{summary['final_val_loss']['mean']:.2f} ± {summary['final_val_loss']['ci95']:.2f}",
            }
        )
    return pd.DataFrame(rows)


def anova_table(statistics, image_set, measure="auc"):
    """Return the two-way ANOVA table for one measure from the shipped statistics file."""
    effects = statistics["datasets"][image_set]["anova"][measure]
    rows = []
    for name in ("Wnt", "CCL5", "Wnt x CCL5"):
        effect = effects[name]
        rows.append(
            {
                "Effect": name,
                "F": round(effect["F"], 2),
                "p": effect["p"],
                "partial eta^2": round(effect["partial_eta2"], 3),
                "df": f"{effect['df'][0]}, {effect['df'][1]}",
            }
        )
    return pd.DataFrame(rows)


def interaction_summary(statistics, image_set):
    """Return the ANOVA and permutation-test interaction numbers for AUC."""
    dataset = statistics["datasets"][image_set]
    anova = dataset["anova"]["auc"]["Wnt x CCL5"]
    permutation = dataset["perm_interaction_auc"]
    return {
        "anova_F": anova["F"],
        "anova_p": anova["p"],
        "anova_eta2": anova["partial_eta2"],
        "perm_contrast": permutation["observed_contrast"],
        "perm_p": permutation["p"],
    }


def observed_additive_estimates(per_run_csv, image_set, measure="auc"):
    """Return observed-vs-additive estimates computed from the shipped per-run CSV."""
    subset = per_run_csv[per_run_csv.data == image_set].copy()
    return observed_vs_additive(subset, measure)


def per_run_display_table(per_run_csv, image_set):
    """Return a readable per-run table for one image set."""
    subset = per_run_csv[per_run_csv.data == image_set].copy()
    subset["Condition"] = subset["cond"].map(CONDITION_LABELS)
    display = subset[
        [
            "Condition",
            "seed",
            "auc",
            "final_loss",
            "ept_abs",
            "final_val_loss",
            "final_val_acc",
            "final_train_acc",
        ]
    ].rename(
        columns={
            "seed": "Seed",
            "auc": "AUC",
            "final_loss": "Final train loss",
            "ept_abs": "Sessions to ln 4",
            "final_val_loss": "Held-out loss",
            "final_val_acc": "Held-out accuracy (%)",
            "final_train_acc": "Final train accuracy (%)",
        }
    )
    return display.sort_values(["Condition", "Seed"]).reset_index(drop=True)
