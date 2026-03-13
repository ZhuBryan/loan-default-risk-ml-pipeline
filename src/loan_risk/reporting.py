from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import PLOT_STYLE


def set_plot_style() -> None:
    plt.style.use(PLOT_STYLE)
    plt.rcParams.update(
        {
            "axes.facecolor": "#fbfaf7",
            "figure.facecolor": "#fbfaf7",
            "axes.edgecolor": "#d9d3c7",
            "axes.labelcolor": "#2f2a24",
            "xtick.color": "#2f2a24",
            "ytick.color": "#2f2a24",
            "text.color": "#2f2a24",
            "axes.titleweight": "bold",
            "axes.titlesize": 13,
            "font.size": 10,
        }
    )


def save_eda_overview(full_df: pd.DataFrame, resolved_df: pd.DataFrame, output_path: Path) -> None:
    set_plot_style()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))

    outcome_counts = full_df["actual_outcome"].value_counts().reindex(["repaid", "defaulted", "ongoing"], fill_value=0)
    outcome_colors = ["#3d7ea6", "#b85c38", "#d1a83f"]
    axes[0].bar(outcome_counts.index, outcome_counts.values, color=outcome_colors)
    axes[0].set_title("Outcome Mix")
    axes[0].set_ylabel("Applications")

    employment_default = (
        resolved_df.groupby("employment_status", observed=False)["is_default"]
        .mean()
        .reindex(["employed", "self_employed", "unemployed"])
        .fillna(0.0)
    )
    axes[1].bar(employment_default.index, employment_default.values, color="#c77d36")
    axes[1].set_title("Default Rate by Employment")
    axes[1].set_ylabel("Resolved default rate")
    axes[1].set_ylim(0, max(0.05, employment_default.max() * 1.2))

    documentation_default = (
        resolved_df.groupby("documentation_status", observed=False)["is_default"]
        .mean()
        .reindex(["verified_or_close", "large_mismatch", "missing_docs"])
        .fillna(0.0)
    )
    axes[2].bar(documentation_default.index, documentation_default.values, color="#7a8f57")
    axes[2].set_title("Default Rate by Documentation")
    axes[2].set_ylabel("Resolved default rate")
    axes[2].set_ylim(0, max(0.05, documentation_default.max() * 1.2))
    axes[2].tick_params(axis="x", rotation=20)

    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_probability_distributions(
    y_true: np.ndarray,
    baseline_scores: np.ndarray,
    model_scores: np.ndarray,
    output_path: Path,
) -> None:
    set_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), sharey=True)
    bins = np.linspace(0, 1, 16)

    for axis, scores, title in zip(
        axes,
        [baseline_scores, model_scores],
        ["Baseline risk score", "Model default probability"],
        strict=False,
    ):
        axis.hist(scores[y_true == 0], bins=bins, alpha=0.7, label="Repaid", color="#3d7ea6")
        axis.hist(scores[y_true == 1], bins=bins, alpha=0.7, label="Defaulted", color="#b85c38")
        axis.set_title(title)
        axis.set_xlabel("Risk score")
        axis.set_ylabel("Applicants")
        axis.legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_confusion_matrices(
    baseline_confusion: dict[str, int],
    model_confusion: dict[str, int],
    output_path: Path,
) -> None:
    set_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    matrices = [
        np.array([[baseline_confusion["tn"], baseline_confusion["fp"]], [baseline_confusion["fn"], baseline_confusion["tp"]]]),
        np.array([[model_confusion["tn"], model_confusion["fp"]], [model_confusion["fn"], model_confusion["tp"]]]),
    ]
    titles = ["Baseline", "Chosen model"]

    for axis, matrix, title in zip(axes, matrices, titles, strict=False):
        heatmap = axis.imshow(matrix, cmap="YlOrBr")
        axis.set_title(title)
        axis.set_xticks([0, 1], labels=["Predicted safe", "Predicted risk"])
        axis.set_yticks([0, 1], labels=["Actual safe", "Actual default"])
        for row in range(2):
            for column in range(2):
                axis.text(column, row, int(matrix[row, column]), ha="center", va="center", fontsize=12, weight="bold")
        fig.colorbar(heatmap, ax=axis, fraction=0.046, pad=0.04)

    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_feature_importance(importance_df: pd.DataFrame, output_path: Path, top_n: int = 12) -> None:
    set_plot_style()
    plot_df = importance_df.head(top_n).sort_values("importance")

    fig, axis = plt.subplots(figsize=(10, 6))
    axis.barh(plot_df["feature_label"], plot_df["importance"], color="#c77d36")
    axis.set_title("Top validation permutation importance")
    axis.set_xlabel("AUC drop when the feature is shuffled")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_fairness_plot(fairness_df: pd.DataFrame, output_path: Path) -> None:
    set_plot_style()
    groups = ["employed", "self_employed", "unemployed"]
    policies = ["baseline", "model"]
    x = np.arange(len(groups))
    width = 0.35

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    colors = {"baseline": "#c77d36", "model": "#3d7ea6"}

    for offset, policy in enumerate(policies):
        policy_df = fairness_df[fairness_df["policy"] == policy].set_index("employment_status").reindex(groups)
        approval_values = policy_df["approval_rate"].to_numpy()
        default_values = policy_df["approved_book_default_rate"].fillna(0.0).to_numpy()

        axes[0].bar(x + (offset - 0.5) * width, approval_values, width=width, color=colors[policy], label=policy.title())
        axes[1].bar(x + (offset - 0.5) * width, default_values, width=width, color=colors[policy], label=policy.title())

    axes[0].set_title("Approval rate by employment group")
    axes[0].set_xticks(x, groups)
    axes[0].set_ylim(0, 1)
    axes[0].legend()

    axes[1].set_title("Default rate among approved applicants")
    axes[1].set_xticks(x, groups)
    axes[1].set_ylim(0, max(0.05, float(fairness_df["approved_book_default_rate"].fillna(0.0).max()) * 1.2))
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_local_explanation(contribution_df: pd.DataFrame, output_path: Path, applicant_id: str) -> None:
    set_plot_style()
    plot_df = contribution_df.head(10).sort_values("contribution")
    colors = np.where(plot_df["contribution"] >= 0, "#b85c38", "#3d7ea6")

    fig, axis = plt.subplots(figsize=(10, 5.5))
    axis.barh(plot_df["feature_label"], plot_df["contribution"], color=colors)
    axis.set_title(f"Why {applicant_id} was flagged")
    axis.set_xlabel("Contribution to default log-odds")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    header_line = "| " + " | ".join(headers) + " |"
    divider_line = "| " + " | ".join(["---"] * len(headers)) + " |"
    body_lines = ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join([header_line, divider_line, *body_lines])


def format_pct(value: float) -> str:
    if pd.isna(value):
        return "n/a"
    return f"{value * 100:.1f}%"


def format_float(value: float, digits: int = 3) -> str:
    if pd.isna(value):
        return "n/a"
    return f"{value:.{digits}f}"
