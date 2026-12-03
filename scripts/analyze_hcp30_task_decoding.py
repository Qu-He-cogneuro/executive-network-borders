#!/usr/bin/env python3
"""LOSO decoding of cognitive-demand task identity from refined border vertices."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_carit_refined_vertex_glm import mask_indices

TASKS = ["WM", "RELATIONAL", "LANGUAGE"]


def cli():
    p = argparse.ArgumentParser()
    p.add_argument("--contrast-npz", type=Path, required=True)
    p.add_argument("--mask-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--permutations", type=int, default=1000)
    p.add_argument("--seed", type=int, default=20260726)
    return p.parse_args()


def target_union(mask_dir):
    masks, _ = mask_indices(mask_dir)
    indices, labels = [], []
    for target, hemis in masks.items():
        for hemi, values in hemis.items():
            dense = np.asarray(values["dense_index"], int)
            indices.extend(dense)
            labels.extend([target] * len(dense))
    order = np.argsort(indices)
    return np.asarray(indices, int)[order], np.asarray(labels)[order]


def build_subject_task(npz, dense):
    data = np.load(npz)
    meta = pd.DataFrame(
        {
            "subject": data["subject"].astype(str),
            "task": data["task"].astype(str),
            "run": data["run"].astype(str),
        }
    )
    x, rows = [], []
    for (subject, task), idx in meta.groupby(["subject", "task"]).groups.items():
        x.append(data["psc"][list(idx)][:, dense].mean(axis=0))
        rows.append({"subject": subject, "task": task})
    return np.asarray(x), pd.DataFrame(rows)


def transform(train, test, mode):
    if mode == "magnitude":
        mean, sd = train.mean(axis=0), train.std(axis=0)
        sd[sd < 1e-8] = 1
        return (train - mean) / sd, (test - mean) / sd
    if mode == "topography":

        def normalize(a):
            a = a - a.mean(axis=1, keepdims=True)
            norm = np.linalg.norm(a, axis=1, keepdims=True)
            return a / np.maximum(norm, 1e-8)

        return normalize(train), normalize(test)
    raise ValueError(mode)


def loso(x, meta, labels, mode):
    predictions = []
    for subject in sorted(meta.subject.unique()):
        train_mask = meta.subject.to_numpy() != subject
        test_mask = ~train_mask
        train_x, test_x = transform(x[train_mask], x[test_mask], mode)
        train_y = labels[train_mask]
        centroids = np.stack([train_x[train_y == task].mean(axis=0) for task in TASKS])
        if mode == "topography":
            centroids -= centroids.mean(axis=1, keepdims=True)
            centroids /= np.maximum(np.linalg.norm(centroids, axis=1, keepdims=True), 1e-8)
            scores = test_x @ centroids.T
        else:
            # Negative squared Euclidean distance.
            scores = -((test_x[:, None, :] - centroids[None, :, :]) ** 2).mean(axis=2)
        pred = np.asarray(TASKS)[np.argmax(scores, axis=1)]
        for row, prediction, score in zip(meta[test_mask].itertuples(), pred, scores):
            predictions.append(
                {
                    "subject": row.subject,
                    "true_task": row.task,
                    "predicted_task": prediction,
                    "mode": mode,
                    **{f"score_{task}": value for task, value in zip(TASKS, score)},
                }
            )
    return pd.DataFrame(predictions)


def permutation_test(x, meta, mode, n, seed):
    rng = np.random.default_rng(seed)
    observed = loso(x, meta, meta.task.to_numpy(), mode)
    observed_accuracy = np.mean(observed.true_task == observed.predicted_task)
    null = np.zeros(n)
    for permutation in range(n):
        labels = meta.task.to_numpy().copy()
        for subject in meta.subject.unique():
            idx = np.flatnonzero(meta.subject.to_numpy() == subject)
            labels[idx] = rng.permutation(labels[idx])
        pred = loso(x, meta, labels, mode)
        # Compare predicted permuted labels to the permuted labels used in training/testing.
        truth = []
        label_map = {(row.subject, row.task): lab for row, lab in zip(meta.itertuples(), labels)}
        for row in pred.itertuples():
            truth.append(label_map[(row.subject, row.true_task)])
        null[permutation] = np.mean(np.asarray(truth) == pred.predicted_task.to_numpy())
    p = (1 + np.sum(null >= observed_accuracy)) / (1 + n)
    return observed, observed_accuracy, null, p


def make_figure(results, nulls, summary, output):
    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), constrained_layout=True)
    for ax, mode in zip(axes[:2], ["magnitude", "topography"]):
        q = results[results["mode"] == mode]
        matrix = pd.crosstab(q.true_task, q.predicted_task, normalize="index").reindex(
            index=TASKS, columns=TASKS, fill_value=0
        )
        image = ax.imshow(matrix, vmin=0, vmax=1, cmap="Blues")
        for i in range(3):
            for j in range(3):
                ax.text(
                    j,
                    i,
                    f"{100*matrix.iloc[i,j]:.0f}%",
                    ha="center",
                    va="center",
                    color="white" if matrix.iloc[i, j] > 0.55 else "black",
                )
        ax.set_xticks(range(3), TASKS, rotation=20)
        ax.set_yticks(range(3), TASKS)
        ax.set(
            xlabel="Predicted",
            ylabel="Observed",
            title=f"{'A' if mode == 'magnitude' else 'B'}  {mode.capitalize()} decoding",
        )
    ax = axes[2]
    colors = {"magnitude": "#2166AC", "topography": "#B2182B"}
    for mode in ["magnitude", "topography"]:
        ax.hist(
            nulls[mode],
            bins=np.linspace(0, 1, 31),
            alpha=0.55,
            color=colors[mode],
            label=f"{mode} null",
        )
        ax.axvline(summary[mode]["accuracy"], color=colors[mode], lw=3)
    ax.axvline(1 / 3, color=".3", ls="--", label="chance")
    ax.set(
        xlabel="LOSO accuracy", ylabel="Permutations", title="C  Subject-wise permutation inference"
    )
    ax.legend(frameon=False, fontsize=9)
    fig.suptitle(
        "Cross-subject decoding of cognitive-demand task from 166 border vertices",
        fontsize=17,
        weight="bold",
    )
    fig.savefig(output, dpi=300, bbox_inches="tight")
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def main():
    a = cli()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    dense, target_labels = target_union(a.mask_dir)
    x, meta = build_subject_task(a.contrast_npz, dense)
    all_results, nulls, summary = [], {}, {}
    for i, mode in enumerate(["magnitude", "topography"]):
        result, accuracy, null, p = permutation_test(x, meta, mode, a.permutations, a.seed + i)
        all_results.append(result)
        nulls[mode] = null
        summary[mode] = {
            "accuracy": float(accuracy),
            "permutation_p": float(p),
            "null_mean": float(null.mean()),
            "null_sd": float(null.std(ddof=1)),
        }
    results = pd.concat(all_results, ignore_index=True)
    results.to_csv(a.output_dir / "task_decoding_predictions.tsv", sep="\t", index=False)
    np.savez_compressed(a.output_dir / "task_decoding_nulls.npz", **nulls)
    make_figure(results, nulls, summary, a.output_dir / "figure_hcp_task_decoding.png")
    payload = {
        "subjects": int(meta.subject.nunique()),
        "samples": len(meta),
        "features": len(dense),
        "permutations": a.permutations,
        "methods": {
            "magnitude": "Feature-standardized nearest-centroid LOSO classifier.",
            "topography": "Within-map demeaned/unit-normalized correlation centroid classifier.",
            "permutation": "Task labels permuted within subject, preserving repeated-measures structure.",
        },
        "results": summary,
    }
    (a.output_dir / "run_summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
