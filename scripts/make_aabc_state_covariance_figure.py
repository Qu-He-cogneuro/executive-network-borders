#!/usr/bin/env python3
"""Poster figure comparing CARIT and rest covariance topology and aging."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TARGETS = ["updating", "inhibition", "switching"]
NETWORKS = ["Default", "Cingulo-Opercular", "Dorsal-attention"]
SHORT = {"Default": "DMN", "Cingulo-Opercular": "CON", "Dorsal-attention": "DAN"}


def cli():
    p = argparse.ArgumentParser()
    p.add_argument("--metrics", type=Path, required=True)
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    return p.parse_args()


def heatmap(ax, data, prefix, title):
    baseline = data[data.event.eq("V1")]
    matrix = np.array(
        [
            [baseline.loc[baseline.target.eq(t), f"{prefix}_to_{n}"].mean() for n in NETWORKS]
            for t in TARGETS
        ]
    )
    # Display topology rather than incomparable covariance units: standardize
    # the nine cell means within each acquisition/estimator.
    matrix_z = (matrix - matrix.mean()) / matrix.std(ddof=1)
    im = ax.imshow(matrix_z, cmap="RdBu_r", vmin=-1.8, vmax=1.8, aspect="auto")
    ax.set_xticks(range(3), [SHORT[n] for n in NETWORKS])
    ax.set_yticks(range(3), TARGETS)
    for i in range(3):
        for j in range(3):
            ax.text(
                j,
                i,
                f"{matrix_z[i, j]:.1f}",
                ha="center",
                va="center",
                color="white" if abs(matrix_z[i, j]) > 1.1 else "#222",
            )
    ax.set_title(title, weight="bold", fontsize=10.5)
    return im


def forest(ax, models, term, title):
    labels = [
        "CARIT amplitude",
        "CARIT full specificity",
        "CARIT partial specificity",
        "Rest amplitude",
        "Rest full specificity",
        "Rest partial specificity",
        "CBF",
        "ATT",
    ]
    panel = (
        models[
            models.target.eq("inhibition")
            & models.term.eq(term)
            & models.outcome_label.isin(labels)
        ]
        .set_index("outcome_label")
        .loc[labels]
        .reset_index()
    )
    y = np.arange(len(panel))
    sig = panel.q_within_term < 0.05
    ax.errorbar(
        panel.estimate_std,
        y,
        xerr=[panel.estimate_std - panel.ci_low, panel.ci_high - panel.estimate_std],
        fmt="none",
        color="#796575",
        capsize=2,
    )
    ax.scatter(panel.estimate_std, y, s=42, color=np.where(sig, "#762A83", "#B8B1B6"), zorder=3)
    ax.axvline(0, color=".35", lw=1)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel("Standardized estimate (95% CI)")
    ax.set_title(title, weight="bold")


def main():
    a = cli()
    a.output.parent.mkdir(parents=True, exist_ok=True)
    metrics = pd.read_csv(a.metrics, sep="\t", low_memory=False)
    models = pd.read_csv(a.models, sep="\t")
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
        }
    )
    fig = plt.figure(figsize=(15, 9), constrained_layout=True)
    grid = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1.35, 1.35])
    heat_axes = [fig.add_subplot(grid[i, j]) for i in range(2) for j in range(2)]
    specs = [
        ("rest_full", "A  Rest · full covariance"),
        ("carit_full", "B  CARIT · full covariance"),
        ("rest_partial", "C  Rest · partial covariance"),
        ("carit_partial", "D  CARIT · partial covariance"),
    ]
    image = None
    for ax, (prefix, title) in zip(heat_axes, specs):
        image = heatmap(ax, metrics, prefix, title)
    fig.colorbar(image, ax=heat_axes, label="Topology z-score of cell mean", shrink=0.72)
    forest(
        fig.add_subplot(grid[:, 2]),
        models,
        "baseline_age_c",
        "E  Cross-sectional age\n(SD per year)",
    )
    forest(
        fig.add_subplot(grid[:, 3]),
        models,
        "time_years",
        "F  Within-person change\n(SD per follow-up year)",
    )
    fig.suptitle(
        "Refined border targets: task-state coupling and longitudinal aging · AABC Release 2",
        fontsize=16,
        weight="bold",
    )
    fig.savefig(a.output, dpi=300, bbox_inches="tight")
    fig.savefig(a.output.with_suffix(".pdf"), bbox_inches="tight")


if __name__ == "__main__":
    main()
