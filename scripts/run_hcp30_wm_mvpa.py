#!/usr/bin/env python3
"""Leakage-controlled HCP-YA 2-back vs 0-back border-target MVPA.

Block-wise LS-A beta patterns are estimated for the eight WM blocks per run.
Published fixed masks are compared with feature-count-matched bilateral local
targets selected exclusively inside the training run and evaluated in the
opposite phase-encoding run. The procedure is reversed (LR->RL and RL->LR).
"""

from __future__ import annotations

import argparse
import io
import json
import re
import warnings
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.optimize import minimize
from scipy.sparse.csgraph import dijkstra
from scipy.stats import pearsonr, rankdata, ttest_rel
from statsmodels.stats.multitest import multipletests

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_hcp30_border_peakness import (
    COLORS,
    dense_vertex_maps,
    region_geometry,
    surface_graph,
)
from run_carit_refined_vertex_glm import dct_highpass, event_regressor, read_events

CONDITIONS = [
    "0bk_body",
    "0bk_faces",
    "0bk_places",
    "0bk_tools",
    "2bk_body",
    "2bk_faces",
    "2bk_places",
    "2bk_tools",
]


def cli():
    p = argparse.ArgumentParser()
    p.add_argument("--hcp-dir", type=Path, required=True)
    p.add_argument("--mask-dir", type=Path, required=True)
    p.add_argument("--left-surface", type=Path, required=True)
    p.add_argument("--right-surface", type=Path, required=True)
    p.add_argument("--behavior-table", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--tr", type=float, default=0.72)
    p.add_argument("--candidate-limit", type=int, default=25)
    p.add_argument("--permutations", type=int, default=10000)
    p.add_argument("--seed", type=int, default=20260727)
    return p.parse_args()


def auc_score(y, score):
    y = np.asarray(y, int)
    score = np.asarray(score, float)
    n1, n0 = np.sum(y == 1), np.sum(y == 0)
    if n1 == 0 or n0 == 0:
        return np.nan
    ranks = rankdata(score)
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def logistic_fit_predict(train_x, train_y, test_x, l2=1.0):
    mean = train_x.mean(axis=0)
    sd = train_x.std(axis=0, ddof=1)
    sd[sd < 1e-8] = 1
    x = (train_x - mean) / sd
    z = (test_x - mean) / sd
    y = np.asarray(train_y, float)

    # Intercept is unpenalized.
    def objective(theta):
        eta = theta[0] + x @ theta[1:]
        loss = np.logaddexp(0, eta).sum() - y @ eta
        loss += 0.5 * l2 * (theta[1:] @ theta[1:])
        gradient = np.r_[
            np.sum(expit(eta) - y),
            x.T @ (expit(eta) - y) + l2 * theta[1:],
        ]
        return loss, gradient

    result = minimize(
        lambda t: objective(t)[0],
        np.zeros(x.shape[1] + 1),
        jac=lambda t: objective(t)[1],
        method="L-BFGS-B",
        options={"maxiter": 150},
    )
    return result.x[0] + z @ result.x[1:]


def representation(x, mode):
    x = np.asarray(x, float)
    if mode == "raw":
        return x
    if mode == "demeaned":
        return x - x.mean(axis=1, keepdims=True)
    raise ValueError(f"Unknown representation: {mode}")


def internal_cv_auc(patterns, labels, categories, features, mode):
    data = representation(patterns[:, features], mode)
    scores, truth = [], []
    for category in np.unique(categories):
        test = categories == category
        train = ~test
        decision = logistic_fit_predict(
            data[train],
            labels[train],
            data[test],
        )
        scores.extend(decision)
        truth.extend(labels[test])
    return auc_score(truth, scores)


def build_trial_design(events, movement, ntime, tr, cutoff=200.0):
    columns, names = [], []
    for condition, ev in events.items():
        canonical = event_regressor(ev, ntime, tr)
        derivative = np.gradient(canonical, tr)
        denom = canonical @ canonical
        if denom:
            derivative -= canonical * (canonical @ derivative / denom)
        columns.extend([canonical, derivative])
        names.extend([condition, condition + "_derivative"])
    movement = np.asarray(movement, float)
    movement -= movement.mean(axis=0)
    sd = movement.std(axis=0)
    movement = movement[:, sd > 1e-10] / sd[sd > 1e-10]
    columns.extend(movement.T)
    names.extend([f"motion_{i}" for i in range(movement.shape[1])])
    hp = dct_highpass(ntime, tr, cutoff)
    columns.extend(hp.T)
    names.extend([f"hp_{i}" for i in range(hp.shape[1])])
    columns.append(np.ones(ntime))
    names.append("intercept")
    kept, kept_names, rank = [], [], 0
    for col, name in zip(columns, names):
        candidate = np.column_stack(kept + [col])
        new_rank = np.linalg.matrix_rank(candidate)
        if new_rank > rank:
            kept.append(col)
            kept_names.append(name)
            rank = new_rank
    return np.column_stack(kept), kept_names


def extract_patterns(archives, local_dense, tr):
    union = np.unique(local_dense)
    lookup = {int(d): i for i, d in enumerate(union)}
    patterns, failures = {}, []
    for archive in archives:
        subject = re.match(r"(\d+)_", archive.name).group(1)
        try:
            with zipfile.ZipFile(archive) as zf:
                names = zf.namelist()
                for run in ("LR", "RL"):
                    suffix = (
                        f"tfMRI_WM_{run}/"
                        f"tfMRI_WM_{run}_Atlas_MSMAll_hp0_clean_rclean_tclean.dtseries.nii"
                    )
                    member = next(n for n in names if n.endswith(suffix))
                    base = member.rsplit("/", 1)[0]
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        image = nib.Cifti2Image.from_bytes(zf.read(member))
                    y = np.asarray(image.dataobj, dtype=np.float32)[:, union].astype(float)
                    events = {
                        condition: read_events(zf.read(f"{base}/EVs/{condition}.txt"))
                        for condition in CONDITIONS
                    }
                    motion = np.loadtxt(
                        io.StringIO(zf.read(f"{base}/Movement_Regressors.txt").decode())
                    )
                    x, names_x = build_trial_design(events, motion, len(y), tr)
                    beta = np.linalg.pinv(x) @ y
                    fitted = x @ beta
                    residual = y - fitted
                    residual_sd = residual.std(axis=0, ddof=max(1, x.shape[1]))
                    residual_sd[residual_sd < 1e-8] = 1
                    rows = [names_x.index(c) for c in CONDITIONS]
                    trial_beta = beta[rows] / residual_sd
                    patterns[(subject, run)] = {
                        "x": np.asarray(trial_beta, np.float32),
                        "labels": np.array([0] * 4 + [1] * 4, int),
                        "categories": np.array(["body", "faces", "places", "tools"] * 2),
                        "dense": union,
                        "lookup": lookup,
                    }
                    del image, y
        except Exception as exc:
            failures.append({"archive": str(archive), "error": repr(exc)})
        print(f"WM beta patterns {subject}", flush=True)
    return patterns, failures


def nearest_feature_set(center_dense, n, hemi, maps, graph, allowed_dense):
    center_vertex = maps[hemi]["d2v"][int(center_dense)]
    distances = dijkstra(graph, directed=False, indices=center_vertex, limit=12.0)
    candidates = np.asarray(allowed_dense, int)
    vertices = np.array([maps[hemi]["d2v"][int(d)] for d in candidates])
    order = np.argsort(distances[vertices])
    return candidates[order[:n]]


def select_hemisphere(train, target, hemi, geometry, maps, graphs, candidate_limit, mode):
    dense = geometry[(target, hemi)]["search10"]
    positions = np.array([train["lookup"][int(d)] for d in dense])
    search = representation(train["x"][:, positions], mode)
    contrast = search[train["labels"] == 1].mean(0) - search[train["labels"] == 0].mean(0)
    ranked = dense[np.argsort(np.abs(contrast))[-candidate_limit:]]
    n = len(geometry[(target, hemi)]["exact"])
    best = None
    for center in ranked:
        selected_dense = nearest_feature_set(center, n, hemi, maps, graphs[hemi], dense)
        features = np.array([train["lookup"][int(d)] for d in selected_dense])
        auc = internal_cv_auc(train["x"], train["labels"], train["categories"], features, mode)
        if best is None or auc > best["cv_auc"]:
            best = {
                "center_dense": int(center),
                "selected_dense": selected_dense,
                "cv_auc": float(auc),
            }
    return best


def decode(patterns, geometry, maps, graphs, candidate_limit):
    rows = []
    subjects = sorted({k[0] for k in patterns})
    for subject in subjects:
        for train_run, test_run in (("LR", "RL"), ("RL", "LR")):
            if (subject, train_run) not in patterns or (subject, test_run) not in patterns:
                continue
            train, test = patterns[(subject, train_run)], patterns[(subject, test_run)]
            for target in COLORS:
                for mode in ("raw", "demeaned"):
                    fixed_dense = np.unique(
                        np.concatenate([geometry[(target, h)]["exact"] for h in ("LEFT", "RIGHT")])
                    )
                    fixed_features = np.array([train["lookup"][int(d)] for d in fixed_dense])
                    fixed_scores = logistic_fit_predict(
                        representation(train["x"][:, fixed_features], mode),
                        train["labels"],
                        representation(test["x"][:, fixed_features], mode),
                    )
                    selected, centers, internal = [], [], []
                    for hemi in ("LEFT", "RIGHT"):
                        best = select_hemisphere(
                            train, target, hemi, geometry, maps, graphs, candidate_limit, mode
                        )
                        selected.extend(best["selected_dense"])
                        centers.append(best["center_dense"])
                        internal.append(best["cv_auc"])
                    selected = np.asarray(selected, int)
                    selected_features = np.array([train["lookup"][int(d)] for d in selected])
                    individual_scores = logistic_fit_predict(
                        representation(train["x"][:, selected_features], mode),
                        train["labels"],
                        representation(test["x"][:, selected_features], mode),
                    )
                    fixed_auc = auc_score(test["labels"], fixed_scores)
                    individual_auc = auc_score(test["labels"], individual_scores)
                    rows.append(
                        {
                            "subject": subject,
                            "target": target,
                            "representation": mode,
                            "train_run": train_run,
                            "test_run": test_run,
                            "fixed_auc": fixed_auc,
                            "individualized_auc": individual_auc,
                            "auc_gain": individual_auc - fixed_auc,
                            "train_internal_cv_auc": np.mean(internal),
                            "left_center_dense": centers[0],
                            "right_center_dense": centers[1],
                            "n_features": len(selected),
                        }
                    )
    return pd.DataFrame(rows)


def inference(results, permutations, seed):
    rng = np.random.default_rng(seed)
    subject = results.groupby(["subject", "target", "representation"], as_index=False).agg(
        fixed_auc=("fixed_auc", "mean"),
        individualized_auc=("individualized_auc", "mean"),
        auc_gain=("auc_gain", "mean"),
    )
    rows = []
    for (mode, target), g in subject.groupby(["representation", "target"]):
        paired = ttest_rel(g.individualized_auc, g.fixed_auc)
        observed = g.auc_gain.mean()
        null = np.empty(permutations)
        values = g.auc_gain.to_numpy()
        for i in range(permutations):
            null[i] = np.mean(values * rng.choice([-1, 1], len(values)))
        p = (1 + np.sum(np.abs(null) >= abs(observed))) / (1 + permutations)
        chance_p = {}
        for metric in ("fixed_auc", "individualized_auc"):
            centered = g[metric].to_numpy() - 0.5
            null_chance = np.empty(permutations)
            for i in range(permutations):
                null_chance[i] = np.mean(centered * rng.choice([-1, 1], len(centered)))
            chance_p[metric] = (1 + np.sum(np.abs(null_chance) >= abs(centered.mean()))) / (
                1 + permutations
            )
        rows.append(
            {
                "representation": mode,
                "target": target,
                "n": len(g),
                "fixed_auc": g.fixed_auc.mean(),
                "individualized_auc": g.individualized_auc.mean(),
                "mean_gain": observed,
                "se_gain": g.auc_gain.std(ddof=1) / np.sqrt(len(g)),
                "paired_t": paired.statistic,
                "paired_p": paired.pvalue,
                "signflip_p": p,
                "fixed_vs_chance_p": chance_p["fixed_auc"],
                "individualized_vs_chance_p": chance_p["individualized_auc"],
            }
        )
    tests = pd.DataFrame(rows)
    tests["q_signflip"] = np.nan
    for mode, idx in tests.groupby("representation").groups.items():
        tests.loc[idx, "q_signflip"] = multipletests(tests.loc[idx, "signflip_p"], method="fdr_bh")[
            1
        ]
    chance_columns = ["fixed_vs_chance_p", "individualized_vs_chance_p"]
    tests["fixed_vs_chance_q"] = np.nan
    tests["individualized_vs_chance_q"] = np.nan
    for mode, idx in tests.groupby("representation").groups.items():
        flat = tests.loc[idx, chance_columns].to_numpy().ravel()
        corrected = multipletests(flat, method="fdr_bh")[1].reshape(-1, 2)
        tests.loc[idx, "fixed_vs_chance_q"] = corrected[:, 0]
        tests.loc[idx, "individualized_vs_chance_q"] = corrected[:, 1]
    return subject, tests


def behavior_associations(subject_auc, behavior_path, permutations, seed):
    rng = np.random.default_rng(seed)
    behavior = pd.read_csv(behavior_path, sep="\t")
    behavior["subject"] = behavior["subject"].astype(str)
    subject_auc = subject_auc.copy()
    subject_auc["subject"] = subject_auc["subject"].astype(str)
    wm = (
        behavior[behavior.task == "WM"]
        .groupby("subject", as_index=False)
        .agg(
            performance=("performance", "mean"),
            motion=("mean_relative_rms", "mean"),
        )
    )
    data = subject_auc.merge(wm, on="subject", how="inner")
    rows = []
    for (mode, target), g in data.groupby(["representation", "target"]):
        for metric in ("fixed_auc", "individualized_auc", "auc_gain"):
            q = g[[metric, "performance", "motion"]].dropna()
            design = np.column_stack([np.ones(len(q)), q.motion])
            x = q[metric].to_numpy()
            y = q.performance.to_numpy()
            xr = x - design @ (np.linalg.pinv(design) @ x)
            yr = y - design @ (np.linalg.pinv(design) @ y)
            observed = pearsonr(xr, yr).statistic
            null = np.empty(permutations)
            for i in range(permutations):
                null[i] = pearsonr(xr, rng.permutation(yr)).statistic
            p = (1 + np.sum(np.abs(null) >= abs(observed))) / (1 + permutations)
            rows.append(
                {
                    "representation": mode,
                    "target": target,
                    "metric": metric,
                    "n": len(q),
                    "partial_r_motion": observed,
                    "permutation_p": p,
                }
            )
    out = pd.DataFrame(rows)
    out["q"] = multipletests(out.permutation_p, method="fdr_bh")[1]
    return data, out


def make_figure(runwise, subject, tests, behavior_tests, output):
    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(13, 10), constrained_layout=True)
    for panel, mode, title in [
        (axes[0, 0], "raw", "A  Raw noise-normalized patterns"),
        (axes[1, 0], "demeaned", "C  Within-block mean removed"),
    ]:
        for i, target in enumerate(COLORS):
            g = subject[(subject.target == target) & (subject.representation == mode)]
            for row in g.itertuples():
                panel.plot(
                    [i - 0.12, i + 0.12],
                    [row.fixed_auc, row.individualized_auc],
                    color=COLORS[target],
                    alpha=0.16,
                    lw=0.8,
                )
            panel.scatter(
                np.full(len(g), i - 0.12), g.fixed_auc, color=COLORS[target], alpha=0.45, s=20
            )
            panel.scatter(
                np.full(len(g), i + 0.12),
                g.individualized_auc,
                color=COLORS[target],
                alpha=0.8,
                s=24,
            )
        panel.axhline(0.5, color=".3", ls="--")
        panel.set_xticks(range(3), [x.capitalize() for x in COLORS])
        panel.set(ylabel="Held-out AUC", title=title)

    ax = axes[0, 1]
    fixed = subject.pivot_table(
        index=["subject", "target"], columns="representation", values="fixed_auc"
    ).reset_index()
    for target in COLORS:
        g = fixed[fixed.target == target]
        ax.scatter(g.raw, g.demeaned, color=COLORS[target], label=target, alpha=0.75)
    ax.plot([0.3, 1], [0.3, 1], "--", color=".5")
    ax.axhline(0.5, color=".3", ls=":")
    ax.axvline(0.5, color=".3", ls=":")
    ax.set(
        xlim=(0.3, 1.02),
        ylim=(0.3, 1.02),
        xlabel="Raw fixed-mask AUC",
        ylabel="Demeaned fixed-mask AUC",
        title="B  Magnitude-control sensitivity",
    )
    mean_drop = fixed.groupby("target").apply(
        lambda g: (g.raw - g.demeaned).mean(),
        include_groups=False,
    )
    drop_text = "\n".join(
        f"{target.capitalize()}: ΔAUC={mean_drop[target]:.2f}" for target in COLORS
    )
    ax.text(
        0.04,
        0.96,
        drop_text,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=9,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8},
    )
    ax.legend(frameon=False)

    ax = axes[1, 1]
    x = np.arange(3)
    width = 0.18
    for offset, mode, marker in [(-width, "raw", "o"), (width, "demeaned", "s")]:
        q = (
            tests.set_index(["representation", "target"])
            .loc[[(mode, t) for t in COLORS]]
            .reset_index()
        )
        ax.errorbar(
            x + offset,
            q.mean_gain,
            yerr=1.96 * q.se_gain,
            fmt=marker,
            capsize=4,
            label=mode,
        )
    ax.axhline(0, color=".3")
    ax.set_xticks(x, [t.capitalize() for t in COLORS])
    ax.set(ylabel="Individualized − fixed AUC", title="D  Independent targeting gain (95% CI)")
    ax.legend(frameon=False)
    fig.suptitle(
        "HCP-YA information-based border targeting: 2-back vs 0-back (n=30)",
        fontsize=17,
        weight="bold",
    )
    fig.savefig(output, dpi=300, bbox_inches="tight")
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def main():
    a = cli()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    maps, target_sets = dense_vertex_maps(a.mask_dir)
    surfaces = {
        "LEFT": surface_graph(a.left_surface),
        "RIGHT": surface_graph(a.right_surface),
    }
    graphs = {h: value[1] for h, value in surfaces.items()}
    geometry = region_geometry(maps, target_sets, graphs)
    local = np.unique(
        np.concatenate(
            [
                geometry[(target, hemi)]["search10"]
                for target in COLORS
                for hemi in ("LEFT", "RIGHT")
            ]
        )
    )
    runwise_path = a.output_dir / "hcp_wm_mvpa_runwise.tsv"
    if runwise_path.exists():
        results = pd.read_csv(runwise_path, sep="\t", dtype={"subject": str})
    else:
        results = pd.DataFrame()
    if "representation" in results.columns and set(results.representation) == {"raw", "demeaned"}:
        patterns = {(s, "cached"): None for s in results.subject.unique()}
        failures = []
        print(f"Reused cached MVPA results for {results.subject.nunique()} subjects")
    else:
        patterns, failures = extract_patterns(
            sorted(a.hcp_dir.glob("*_Task3TRecommended.zip")), local, a.tr
        )
        results = decode(patterns, geometry, maps, graphs, a.candidate_limit)
        results.to_csv(runwise_path, sep="\t", index=False)
    subject, tests = inference(results, a.permutations, a.seed)
    subject.to_csv(a.output_dir / "hcp_wm_mvpa_subject.tsv", sep="\t", index=False)
    tests.to_csv(a.output_dir / "hcp_wm_mvpa_tests.tsv", sep="\t", index=False)
    behavior_data, behavior_tests = behavior_associations(
        subject, a.behavior_table, a.permutations, a.seed + 10
    )
    behavior_data.to_csv(a.output_dir / "hcp_wm_mvpa_behavior_data.tsv", sep="\t", index=False)
    behavior_tests.to_csv(a.output_dir / "hcp_wm_mvpa_behavior_tests.tsv", sep="\t", index=False)
    make_figure(
        results,
        subject,
        tests,
        behavior_tests,
        a.output_dir / "figure_hcp_wm_information_targeting.png",
    )
    summary = {
        "subjects": len({k[0] for k in patterns}),
        "failures": failures,
        "samples_per_run": 8,
        "classes": ["0-back", "2-back"],
        "classifier": "L2-regularized logistic regression; training-data z scoring",
        "cross_validation": (
            "LR→RL and RL→LR. Candidate centers restricted to training-run top "
            "univariate vertices; center chosen by four-fold stimulus-category-held-out "
            "AUC entirely within training data; test run untouched until final evaluation."
        ),
        "noise_normalization": "Trial betas divided by vertexwise GLM residual SD.",
        "magnitude_control": (
            "A separate fully train-only pipeline subtracts each block pattern's "
            "mean across the tested features before candidate ranking, internal "
            "category-held-out selection, classifier fitting, and held-out testing."
        ),
        "critical_limitation": (
            "Only eight WM blocks per run; estimates are substantially noisier than "
            "trial-rich event-related MVPA."
        ),
    }
    (a.output_dir / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
