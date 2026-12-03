#!/usr/bin/env python3
"""Spatial peakness and cross-validated individualization for HCP-YA targets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.stats import ttest_1samp
from statsmodels.stats.multitest import multipletests

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_carit_refined_vertex_glm import mask_indices

COLORS = {"updating": "#D95F02", "inhibition": "#1B9E77", "switching": "#5E3C99"}
TASK_ORDER = ["WM", "RELATIONAL", "LANGUAGE"]


def cli():
    p = argparse.ArgumentParser()
    p.add_argument("--contrast-npz", type=Path, required=True)
    p.add_argument("--mask-dir", type=Path, required=True)
    p.add_argument("--core-md", type=Path, required=True)
    p.add_argument("--left-surface", type=Path, required=True)
    p.add_argument("--right-surface", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--null-centers", type=int, default=500)
    p.add_argument("--seed", type=int, default=20260726)
    return p.parse_args()


def surface_graph(path):
    surf = nib.load(path)
    xyz = np.asarray(surf.darrays[0].data, float)
    tri = np.asarray(surf.darrays[1].data, int)
    edges = np.vstack(
        [
            tri[:, [0, 1]],
            tri[:, [1, 2]],
            tri[:, [2, 0]],
            tri[:, [1, 0]],
            tri[:, [2, 1]],
            tri[:, [0, 2]],
        ]
    )
    weights = np.linalg.norm(xyz[edges[:, 0]] - xyz[edges[:, 1]], axis=1)
    graph = coo_matrix((weights, (edges[:, 0], edges[:, 1])), shape=(len(xyz), len(xyz))).tocsr()
    return xyz, graph


def dense_vertex_maps(mask_dir):
    masks, axis = mask_indices(mask_dir)
    maps = {}
    for structure, slc, subaxis in axis.iter_structures():
        if "CORTEX" not in structure:
            continue
        hemi = "LEFT" if structure.endswith("LEFT") else "RIGHT"
        dense = np.arange(axis.size)[slc]
        vertex = np.asarray(subaxis.vertex, int)
        maps[hemi] = {
            "dense": dense,
            "vertex": vertex,
            "v2d": {int(v): int(d) for v, d in zip(vertex, dense)},
            "d2v": {int(d): int(v) for v, d in zip(vertex, dense)},
        }
    target_sets = {}
    for target, hemis in masks.items():
        for hemi, values in hemis.items():
            normalized = {"L": "LEFT", "R": "RIGHT", "LEFT": "LEFT", "RIGHT": "RIGHT"}[hemi]
            target_sets[(target, normalized)] = np.asarray(values["dense_index"], int)
    return maps, target_sets


def region_geometry(maps, target_sets, graphs):
    geometry = {}
    for (target, hemi), dense in target_sets.items():
        seed_vertices = np.array([maps[hemi]["d2v"][int(d)] for d in dense])
        distances = dijkstra(
            graphs[hemi],
            directed=False,
            indices=seed_vertices,
            limit=20.0,
            min_only=False,
        ).min(axis=0)
        available_vertices = maps[hemi]["vertex"]
        available_dense = maps[hemi]["dense"]
        dist_available = distances[available_vertices]
        geometry[(target, hemi)] = {
            "exact": dense,
            "within5": available_dense[(dist_available > 0) & (dist_available <= 5)],
            "ring5_10": available_dense[(dist_available > 5) & (dist_available <= 10)],
            "ring10_15": available_dense[(dist_available > 10) & (dist_available <= 15)],
            "search10": available_dense[dist_available <= 10],
            "distance_full": distances,
        }
    return geometry


def aggregate_maps(npz):
    data = np.load(npz)
    psc = data["psc"]
    meta = pd.DataFrame(
        {
            "subject": data["subject"].astype(str),
            "task": data["task"].astype(str),
            "run": data["run"].astype(str),
        }
    )
    return psc, meta


def profile_and_peakness(psc, meta, geometry):
    rows = []
    for i, record in meta.iterrows():
        for target in COLORS:
            for label in ("exact", "within5", "ring5_10", "ring10_15"):
                dense = np.unique(
                    np.concatenate([geometry[(target, hemi)][label] for hemi in ("LEFT", "RIGHT")])
                )
                rows.append(
                    {
                        **record.to_dict(),
                        "target": target,
                        "zone": label,
                        "response": float(np.mean(psc[i, dense])),
                        "n_vertices": len(dense),
                    }
                )
    profiles = pd.DataFrame(rows)
    subject = profiles.groupby(
        ["subject", "task", "target", "zone"], as_index=False
    ).response.mean()
    wide = subject.pivot(
        index=["subject", "task", "target"], columns="zone", values="response"
    ).reset_index()
    wide["surrounding"] = wide[["ring5_10", "ring10_15"]].mean(axis=1)
    wide["peakness"] = wide["exact"] - wide["surrounding"]
    tests = []
    for (task, target), g in wide.groupby(["task", "target"]):
        z = ttest_1samp(g.peakness, 0)
        tests.append(
            {
                "task": task,
                "target": target,
                "n": len(g),
                "mean_peakness": g.peakness.mean(),
                "se": g.peakness.std(ddof=1) / np.sqrt(len(g)),
                "t": z.statistic,
                "p_parametric": z.pvalue,
            }
        )
    tests = pd.DataFrame(tests)
    tests["q_parametric"] = multipletests(tests.p_parametric, method="fdr_bh")[1]
    return profiles, wide, tests


def spatial_nulls(psc, meta, maps, geometry, core_md_path, graphs, n_centers, seed):
    rng = np.random.default_rng(seed)
    core = np.flatnonzero(np.asarray(nib.load(core_md_path).dataobj)[0] > 0)
    group_maps = {}
    for task in TASK_ORDER:
        idx = np.flatnonzero(meta.task.to_numpy() == task)
        group_maps[task] = psc[idx].mean(axis=0)
    rows = []
    for target in COLORS:
        actual_counts = {}
        for hemi in ("LEFT", "RIGHT"):
            g = geometry[(target, hemi)]
            actual_counts[hemi] = (len(g["exact"]), len(g["ring5_10"]) + len(g["ring10_15"]))
        null_by_task = {task: np.zeros(n_centers) for task in TASK_ORDER}
        for replicate in range(n_centers):
            central_values = {task: [] for task in TASK_ORDER}
            surrounding_values = {task: [] for task in TASK_ORDER}
            for hemi in ("LEFT", "RIGHT"):
                candidates = np.intersect1d(core, maps[hemi]["dense"])
                center_dense = int(rng.choice(candidates))
                center_vertex = maps[hemi]["d2v"][center_dense]
                distances = dijkstra(
                    graphs[hemi], directed=False, indices=center_vertex, limit=25.0
                )
                vertices = maps[hemi]["vertex"]
                order = np.argsort(distances[vertices])
                ordered_dense = maps[hemi]["dense"][order]
                ordered_dist = distances[vertices][order]
                ordered_dense = ordered_dense[np.isfinite(ordered_dist)]
                n_center, n_ring = actual_counts[hemi]
                central = ordered_dense[:n_center]
                surround = ordered_dense[n_center : n_center + n_ring]
                for task in TASK_ORDER:
                    central_values[task].extend(group_maps[task][central])
                    surrounding_values[task].extend(group_maps[task][surround])
            for task in TASK_ORDER:
                value = np.mean(central_values[task]) - np.mean(surrounding_values[task])
                null_by_task[task][replicate] = value
        for task in TASK_ORDER:
            rows.extend(
                {
                    "task": task,
                    "target": target,
                    "replicate": i,
                    "null_peakness": value,
                }
                for i, value in enumerate(null_by_task[task])
            )
    return pd.DataFrame(rows)


def individualization(psc, meta, geometry):
    rows = []
    map_lookup = {(r.subject, r.task, r.run): i for i, r in meta.iterrows()}
    for subject in sorted(meta.subject.unique()):
        for task in TASK_ORDER:
            for train, test in (("LR", "RL"), ("RL", "LR")):
                train_map = psc[map_lookup[(subject, task, train)]]
                test_map = psc[map_lookup[(subject, task, test)]]
                for target in COLORS:
                    selected_all, fixed_all = [], []
                    reverse_selected_all = []
                    search_all = []
                    for hemi in ("LEFT", "RIGHT"):
                        fixed = geometry[(target, hemi)]["exact"]
                        search = geometry[(target, hemi)]["search10"]
                        n = len(fixed)
                        selected = search[np.argsort(train_map[search])[-n:]]
                        selected_test = search[np.argsort(test_map[search])[-n:]]
                        selected_all.extend(selected)
                        fixed_all.extend(fixed)
                        reverse_selected_all.extend(selected_test)
                        search_all.extend(search)
                    selected_all = np.asarray(selected_all, int)
                    fixed_all = np.asarray(fixed_all, int)
                    reverse_selected_all = np.asarray(reverse_selected_all, int)
                    search_all = np.asarray(search_all, int)
                    intersection = len(np.intersect1d(selected_all, reverse_selected_all))
                    union = len(np.union1d(selected_all, reverse_selected_all))
                    local_sd = float(np.std(test_map[search_all], ddof=1))
                    gain = float(test_map[selected_all].mean() - test_map[fixed_all].mean())
                    rows.append(
                        {
                            "subject": subject,
                            "task": task,
                            "target": target,
                            "train_run": train,
                            "test_run": test,
                            "fixed_test_response": float(test_map[fixed_all].mean()),
                            "personalized_test_response": float(test_map[selected_all].mean()),
                            "personalization_gain": gain,
                            # The expected response of a feature-count-matched random
                            # subset is the local search-neighborhood mean.
                            "gain_over_local_mean": float(
                                test_map[selected_all].mean() - test_map[search_all].mean()
                            ),
                            "standardized_gain_over_fixed": (
                                gain / local_sd if local_sd > 0 else np.nan
                            ),
                            "selected_set_jaccard_lr_rl": intersection / union,
                            "n_selected": len(selected_all),
                        }
                    )
    result = pd.DataFrame(rows)
    subject = result.groupby(["subject", "task", "target"], as_index=False).agg(
        personalization_gain=("personalization_gain", "mean"),
        gain_over_local_mean=("gain_over_local_mean", "mean"),
        standardized_gain_over_fixed=("standardized_gain_over_fixed", "mean"),
        fixed_test_response=("fixed_test_response", "mean"),
        personalized_test_response=("personalized_test_response", "mean"),
        selected_set_jaccard_lr_rl=("selected_set_jaccard_lr_rl", "mean"),
    )
    tests = []
    for (task, target), g in subject.groupby(["task", "target"]):
        z = ttest_1samp(g.personalization_gain, 0)
        z_local = ttest_1samp(g.gain_over_local_mean, 0)
        z_standardized = ttest_1samp(g.standardized_gain_over_fixed, 0)
        tests.append(
            {
                "task": task,
                "target": target,
                "n": len(g),
                "mean_gain": g.personalization_gain.mean(),
                "se": g.personalization_gain.std(ddof=1) / np.sqrt(len(g)),
                "mean_jaccard": g.selected_set_jaccard_lr_rl.mean(),
                "t": z.statistic,
                "p": z.pvalue,
                "mean_gain_over_local_mean": g.gain_over_local_mean.mean(),
                "p_gain_over_local_mean": z_local.pvalue,
                "mean_standardized_gain": g.standardized_gain_over_fixed.mean(),
                "p_standardized_gain": z_standardized.pvalue,
            }
        )
    tests = pd.DataFrame(tests)
    tests["q"] = multipletests(tests.p, method="fdr_bh")[1]
    tests["q_gain_over_local_mean"] = multipletests(tests.p_gain_over_local_mean, method="fdr_bh")[
        1
    ]
    tests["q_standardized_gain"] = multipletests(tests.p_standardized_gain, method="fdr_bh")[1]
    return result, subject, tests


def make_figure(profiles, peak_tests, individual_tests, output):
    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(14, 11), constrained_layout=True)
    subject_profiles = profiles.groupby(
        ["subject", "task", "target", "zone"], as_index=False
    ).response.mean()
    zone_order = ["exact", "within5", "ring5_10", "ring10_15"]
    zone_labels = ["Exact mask", "0–5 mm outside", "5–10 mm outside", "10–15 mm outside"]
    for ax, task in zip(axes.flat[:3], TASK_ORDER):
        q = subject_profiles[subject_profiles.task == task]
        for target in COLORS:
            means, cis = [], []
            for zone in zone_order:
                x = q[(q.target == target) & (q.zone == zone)].response
                means.append(x.mean())
                cis.append(1.96 * x.std(ddof=1) / np.sqrt(len(x)))
            ax.errorbar(
                range(4),
                means,
                yerr=cis,
                marker="o",
                capsize=3,
                color=COLORS[target],
                label=target.capitalize(),
            )
        ax.axhline(0, color=".4", lw=0.8)
        ax.set_xticks(range(4), zone_labels, rotation=15)
        ax.set(
            ylabel="Contrast-evoked BOLD response\n(% of mean signal)",
            title=f"{chr(65 + TASK_ORDER.index(task))}  {task}",
        )
        if task == "WM":
            ax.legend(frameon=False, title="Target")
    ax = axes[1, 1]
    x = np.arange(len(TASK_ORDER))
    offsets = [-0.22, 0, 0.22]
    for offset, target in zip(offsets, COLORS):
        q = individual_tests.set_index(["task", "target"])
        means = [q.loc[(task, target), "mean_gain"] for task in TASK_ORDER]
        cis = [1.96 * q.loc[(task, target), "se"] for task in TASK_ORDER]
        ax.errorbar(
            x + offset,
            means,
            yerr=cis,
            fmt="o",
            capsize=3,
            color=COLORS[target],
            label=target.capitalize(),
        )
    ax.axhline(0, color=".3", lw=1)
    ax.set_xticks(x, ["WM", "Relational", "Language"])
    ax.set(
        ylabel=(
            "Opposite-run BOLD response gain\n" "(selected minus fixed target; percentage points)"
        ),
        title="D  Train-run selection, opposite-run evaluation",
    )
    ax.legend(frameon=False)
    fig.suptitle(
        "HCP-YA border topology and cross-validated target individualization (n=30)",
        fontsize=18,
        weight="bold",
    )
    fig.savefig(output, dpi=300, bbox_inches="tight")
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def main():
    a = cli()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    psc, meta = aggregate_maps(a.contrast_npz)
    maps, target_sets = dense_vertex_maps(a.mask_dir)
    surfaces = {"LEFT": surface_graph(a.left_surface), "RIGHT": surface_graph(a.right_surface)}
    graphs = {hemi: value[1] for hemi, value in surfaces.items()}
    geometry = region_geometry(maps, target_sets, graphs)
    profiles, peak_subject, peak_tests = profile_and_peakness(psc, meta, geometry)
    nulls = spatial_nulls(psc, meta, maps, geometry, a.core_md, graphs, a.null_centers, a.seed)
    null_summary = (
        nulls.groupby(["task", "target"])
        .null_peakness.agg(null_mean="mean", null_sd="std")
        .reset_index()
    )
    peak_tests = peak_tests.merge(null_summary, on=["task", "target"], how="left")
    p_spatial = []
    for _, row in peak_tests.iterrows():
        values = nulls[
            (nulls.task == row.task) & (nulls.target == row.target)
        ].null_peakness.to_numpy()
        p_spatial.append((1 + np.sum(values >= row.mean_peakness)) / (1 + len(values)))
    peak_tests["p_spatial_upper"] = p_spatial
    peak_tests["q_spatial_upper"] = multipletests(peak_tests.p_spatial_upper, method="fdr_bh")[1]
    indiv_run, indiv_subject, indiv_tests = individualization(psc, meta, geometry)
    profiles.to_csv(a.output_dir / "distance_profiles_runwise.tsv", sep="\t", index=False)
    peak_subject.to_csv(a.output_dir / "peakness_subject.tsv", sep="\t", index=False)
    peak_tests.to_csv(a.output_dir / "peakness_tests.tsv", sep="\t", index=False)
    nulls.to_csv(
        a.output_dir / "peakness_spatial_nulls.tsv.gz", sep="\t", index=False, compression="gzip"
    )
    indiv_run.to_csv(a.output_dir / "individualization_runwise.tsv", sep="\t", index=False)
    indiv_subject.to_csv(a.output_dir / "individualization_subject.tsv", sep="\t", index=False)
    indiv_tests.to_csv(a.output_dir / "individualization_tests.tsv", sep="\t", index=False)
    make_figure(
        profiles,
        peak_tests,
        indiv_tests,
        a.output_dir / "figure_hcp_border_peakness_individualization.png",
    )
    summary = {
        "subjects": int(meta.subject.nunique()),
        "maps": len(meta),
        "spatial_null_centers_per_target": a.null_centers,
        "spatial_null": (
            "Random centers in core-MD cortex, hemisphere- and vertex-count-matched "
            "central and surrounding sets; one-sided test for greater observed peakness."
        ),
        "individualization": (
            "Top-n vertices selected within each target's bilateral 10-mm neighborhood "
            "in one run and evaluated exclusively in the opposite run; LR/RL reversed."
        ),
    }
    (a.output_dir / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
