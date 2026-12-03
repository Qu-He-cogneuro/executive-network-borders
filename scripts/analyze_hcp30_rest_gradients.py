#!/usr/bin/env python3
"""Matched HCP-YA/AABC parcel resting fingerprints and gradients.

HCP dense runs are parcellated to the same 360 cortical HCP-MMP parcels used by
the released AABC covariance products. Covariance matrices are standardized
within session before cohort comparisons, avoiding raw-unit comparisons across
different release pipelines.
"""

from __future__ import annotations

import argparse
import json
import re
import warnings
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import nibabel as nib
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, ttest_ind
from statsmodels.stats.multitest import multipletests

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_aabc30_rest_gradients import (
    COLORS,
    MATCH,
    NETWORKS,
    align_gradient,
    diffusion_gradient,
    parcel_adjacency,
    target_definitions,
    weighted_mean,
)


def cli():
    p = argparse.ArgumentParser()
    p.add_argument("--hcp-dir", type=Path, required=True)
    p.add_argument("--parcel-reference-zip", type=Path, required=True)
    p.add_argument("--aabc-npz", type=Path, required=True)
    p.add_argument("--area-table", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--surface-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--permutations", type=int, default=10000)
    p.add_argument("--seed", type=int, default=20260727)
    return p.parse_args()


def reference_parcels(path):
    with zipfile.ZipFile(path) as zf:
        member = next(
            n
            for n in zf.namelist()
            if "rfMRI_REST/" in n and n.endswith("_with_Atlas_ROIs_cv.pconn.nii")
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            img = nib.Cifti2Image.from_bytes(zf.read(member))
        axis = img.header.get_axis(0)
    return axis


def vertex_to_dense(brain_axis):
    mapping = {}
    for structure, slc, subaxis in brain_axis.iter_structures():
        if "CORTEX" not in structure:
            continue
        dense = np.arange(brain_axis.size)[slc]
        for d, v in zip(dense, subaxis.vertex):
            mapping[(structure, int(v))] = int(d)
    return mapping


def parcel_dense_indices(parcel_axis, brain_axis):
    mapping = vertex_to_dense(brain_axis)
    result = []
    for vertices in parcel_axis.vertices[:360]:
        dense = []
        for structure, values in vertices.items():
            if "CORTEX" not in structure:
                continue
            dense.extend(
                mapping[(structure, int(v))] for v in values if (structure, int(v)) in mapping
            )
        result.append(np.asarray(dense, int))
    return result


def covariance_from_run(image, parcel_indices):
    # Preserve only parcel means, not dense data, after each run.
    y = np.asarray(image.dataobj, dtype=np.float32)
    pt = np.column_stack([y[:, idx].mean(axis=1) for idx in parcel_indices])
    del y
    time = np.linspace(-1, 1, len(pt))
    design = np.column_stack([np.ones(len(pt)), time])
    pt -= design @ (np.linalg.pinv(design) @ pt)
    # Percent signal using the original temporal mean is ill-defined after
    # temporal ICA in some files. Covariance topology is made comparable later
    # by off-diagonal within-matrix standardization.
    return np.cov(pt, rowvar=False, ddof=1).astype(np.float32)


def read_hcp(archives, parcel_axis):
    matrices, meta, failures = [], [], []
    parcel_indices = None
    for archive in archives:
        subject = re.match(r"(\d+)_", archive.name).group(1)
        subject_matrices = []
        try:
            with zipfile.ZipFile(archive) as zf:
                names = zf.namelist()
                for rest in ("REST1_LR", "REST1_RL", "REST2_LR", "REST2_RL"):
                    suffix = (
                        f"rfMRI_{rest}/rfMRI_{rest}_Atlas_MSMAll_hp2000_"
                        "clean_rclean_tclean.dtseries.nii"
                    )
                    member = next(n for n in names if n.endswith(suffix))
                    try:
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            image = nib.Cifti2Image.from_bytes(zf.read(member))
                    except Exception as exc:
                        failures.append({"subject": subject, "run": rest, "error": repr(exc)})
                        continue
                    if parcel_indices is None:
                        parcel_indices = parcel_dense_indices(parcel_axis, image.header.get_axis(1))
                    matrix = covariance_from_run(image, parcel_indices)
                    matrices.append(matrix)
                    subject_matrices.append(matrix)
                    meta.append({"subject": subject, "run": rest})
                    del image
        except Exception as exc:
            failures.append({"subject": subject, "run": "archive", "error": repr(exc)})
        print(f"Parcellated rest {subject}", flush=True)
    return np.asarray(matrices), pd.DataFrame(meta), failures


def standardize_matrix(matrix):
    x = np.asarray(matrix, float).copy()
    off = x[~np.eye(len(x), dtype=bool)]
    sd = off.std(ddof=1)
    return (x - off.mean()) / sd if sd > 0 else x * np.nan


def metrics(matrices, meta, template, parcel_axis, areas, weights, surface_dir, cohort):
    names = np.asarray(parcel_axis.name[:360], str)
    targets = target_definitions(weights, names)
    adjacency = parcel_adjacency(parcel_axis, surface_dir)
    network_masks = {
        n: pd.to_numeric(areas[n], errors="coerce").fillna(0).to_numpy()[:360] > 0 for n in NETWORKS
    }
    rows, profiles = [], {}
    for i, (matrix, info) in enumerate(zip(matrices, meta.to_dict("records"))):
        zmat = standardize_matrix(matrix)
        gradient, eig = diffusion_gradient(matrix)
        gradient = align_gradient(gradient, template)
        centroid = gradient.mean(axis=0)
        net_centroids = {n: gradient[m].mean(axis=0) for n, m in network_masks.items()}
        for target, (parcels, w) in targets.items():
            profile = weighted_mean(zmat, parcels, w)
            profiles[(cohort, info["subject"], info["run"], target)] = profile
            coordinate = weighted_mean(gradient, parcels, w)
            neighbor_values = []
            for parcel in parcels:
                neighbors = np.flatnonzero(adjacency[parcel])
                neighbor_values.extend(
                    np.linalg.norm(gradient[neighbors] - gradient[parcel], axis=1)
                )
            coupling = {}
            for network, mask in network_masks.items():
                destination = mask.copy()
                destination[parcels] = False
                coupling[network] = float(
                    np.average(zmat[np.ix_(parcels, destination)].mean(axis=1), weights=w)
                )
            rows.append(
                {
                    **info,
                    "cohort": cohort,
                    "target": target,
                    "gradient_1": coordinate[0],
                    "gradient_2": coordinate[1],
                    "gradient_3": coordinate[2],
                    "gradient_eccentricity": np.linalg.norm(coordinate - centroid),
                    "local_transition": float(np.mean(neighbor_values)),
                    "matched_network_distance": np.linalg.norm(
                        coordinate - net_centroids[MATCH[target]]
                    ),
                    "matching_specificity": coupling[MATCH[target]]
                    - np.mean([v for n, v in coupling.items() if n != MATCH[target]]),
                    **{f"coupling_{n}": coupling[n] for n in NETWORKS},
                    "eigenvalue_1": eig[0],
                    "eigenvalue_2": eig[1],
                    "eigenvalue_3": eig[2],
                }
            )
    return pd.DataFrame(rows), profiles


def reliability(profiles, cohort="HCP-YA"):
    keys = [k for k in profiles if k[0] == cohort]
    rows = []
    for i, first in enumerate(keys):
        for second in keys[i + 1 :]:
            # REST1 and REST2 are separate acquisitions. Excluding comparisons
            # within the same REST session prevents LR/RL adjacency from
            # inflating reliability.
            if first[3] != second[3] or first[2].split("_")[0] == second[2].split("_")[0]:
                continue
            rows.append(
                {
                    "target": first[3],
                    "subject_1": first[1],
                    "run_1": first[2],
                    "subject_2": second[1],
                    "run_2": second[2],
                    "same_subject": first[1] == second[1],
                    "profile_r": pearsonr(profiles[first], profiles[second]).statistic,
                }
            )
    return pd.DataFrame(rows)


def identification(profiles, cohort="HCP-YA"):
    keys = [k for k in profiles if k[0] == cohort]
    rows = []
    for query in keys:
        query_session = query[2].split("_")[0]
        gallery_session = "REST2" if query_session == "REST1" else "REST1"
        candidates = [k for k in keys if k[3] == query[3] and k[2].split("_")[0] == gallery_session]
        # A correct identity must actually be present in the independent
        # gallery. This excludes the subject with corrupted REST2 files.
        if not any(k[1] == query[1] for k in candidates):
            continue
        scores = np.array([pearsonr(profiles[query], profiles[c]).statistic for c in candidates])
        best = candidates[int(np.argmax(scores))]
        rows.append(
            {
                "query_subject": query[1],
                "query_run": query[2],
                "target": query[3],
                "gallery_session": gallery_session,
                "identified_subject": best[1],
                "identified_run": best[2],
                "correct": best[1] == query[1],
                "best_r": float(scores.max()),
            }
        )
    return pd.DataFrame(rows)


def identification_null(ident, permutations, seed):
    """Subject-label permutation preserving repeated queries within person."""
    rng = np.random.default_rng(seed)
    rows = []
    for target, group in ident.groupby("target"):
        subjects = np.sort(group.query_subject.unique())
        observed = group.correct.mean()
        null = np.empty(permutations)
        for i in range(permutations):
            mapping = dict(zip(subjects, rng.permutation(subjects)))
            null[i] = np.mean(
                [row.identified_subject == mapping[row.query_subject] for row in group.itertuples()]
            )
        rows.append(
            {
                "target": target,
                "queries": len(group),
                "gallery_subjects": len(subjects),
                "chance_accuracy": 1 / len(subjects),
                "observed_accuracy": observed,
                "permutation_p": (1 + np.sum(null >= observed)) / (permutations + 1),
                "null_mean": null.mean(),
                "null_95": np.quantile(null, 0.95),
            }
        )
    out = pd.DataFrame(rows)
    out["q_permutation"] = multipletests(out.permutation_p, method="fdr_bh")[1]
    return out


def cohort_tests(data, permutations, seed):
    rng = np.random.default_rng(seed)
    outcomes = [
        "matching_specificity",
        "gradient_1",
        "gradient_2",
        "gradient_eccentricity",
        "local_transition",
        "matched_network_distance",
    ]
    rows = []
    # Average HCP runs; AABC already contains one V1 matrix per subject.
    d = data.groupby(["cohort", "subject", "target"], as_index=False)[outcomes].mean()
    for target in MATCH:
        for outcome in outcomes:
            h = d[(d.cohort == "HCP-YA") & (d.target == target)][outcome].dropna().to_numpy()
            a = d[(d.cohort == "AABC-V1") & (d.target == target)][outcome].dropna().to_numpy()
            observed = h.mean() - a.mean()
            pooled = np.concatenate([h, a])
            null = np.empty(permutations)
            for i in range(permutations):
                perm = rng.permutation(pooled)
                null[i] = perm[: len(h)].mean() - perm[len(h) :].mean()
            p = (1 + np.sum(np.abs(null) >= abs(observed))) / (1 + permutations)
            pooled_sd = np.sqrt(
                ((len(h) - 1) * h.var(ddof=1) + (len(a) - 1) * a.var(ddof=1))
                / (len(h) + len(a) - 2)
            )
            rows.append(
                {
                    "target": target,
                    "outcome": outcome,
                    "n_hcp": len(h),
                    "n_aabc": len(a),
                    "hcp_mean": h.mean(),
                    "aabc_mean": a.mean(),
                    "difference_hcp_minus_aabc": observed,
                    "cohen_d": observed / pooled_sd,
                    "permutation_p": p,
                    "welch_p": ttest_ind(h, a, equal_var=False).pvalue,
                }
            )
    out = pd.DataFrame(rows)
    out["q_permutation"] = multipletests(out.permutation_p, method="fdr_bh")[1]
    return out


def make_figure(data, tests, rel, ident, ident_null, output):
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "legend.title_fontsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(14, 10),
        constrained_layout=True,
        gridspec_kw={"height_ratios": [1.12, 0.88]},
    )
    subject = data.groupby(["cohort", "subject", "target"], as_index=False).mean(numeric_only=True)

    # A: the principal biological result.
    ax = axes[0, 0]
    columns = [f"coupling_{n}" for n in NETWORKS]
    rows, labels = [], []
    for cohort in ("HCP-YA", "AABC-V1"):
        for target in COLORS:
            q = subject[(subject.cohort == cohort) & (subject.target == target)]
            rows.append(q[columns].mean().to_numpy())
            labels.append(f"{cohort} · {target}")
    values = np.asarray(rows)
    vmax = np.abs(values).max()
    image = ax.imshow(values, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(3), ["DMN", "CON", "DAN"])
    ax.set_yticks(range(len(labels)), labels)
    for i in range(len(labels)):
        for j in range(3):
            ax.text(
                j,
                i,
                f"{values[i,j]:.2f}",
                ha="center",
                va="center",
                color="white" if abs(values[i, j]) > 0.65 * vmax else "black",
            )
    fig.colorbar(
        image,
        ax=ax,
        label="Within-matrix BOLD covariance z",
        shrink=0.76,
        pad=0.035,
    )
    ax.set_title(
        "A  Within-matrix standardized target profiles\n" "Updating and switching share L_IP1"
    )
    ax.text(
        0.5,
        -0.17,
        "z is relative within each matrix; negative z does not imply negative "
        "covariance.\nUpdating couples relatively more strongly with DAN than DMN.",
        transform=ax.transAxes,
        ha="center",
        fontsize=8,
    )

    # B: show the full correlation distributions rather than only their means.
    ax = axes[0, 1]
    x = np.arange(3)
    for i, target in enumerate(COLORS):
        same = rel[(rel.target == target) & rel.same_subject].profile_r.to_numpy()
        diff = rel[(rel.target == target) & ~rel.same_subject].profile_r.to_numpy()
        for position, values_, alpha in [(i - 0.15, same, 0.85), (i + 0.15, diff, 0.25)]:
            violin = ax.violinplot(
                values_,
                positions=[position],
                widths=0.25,
                showmeans=False,
                showextrema=False,
            )
            body = violin["bodies"][0]
            body.set_facecolor(COLORS[target])
            body.set_edgecolor(COLORS[target])
            body.set_alpha(alpha)
            ax.scatter(
                position,
                np.mean(values_),
                s=28,
                color=COLORS[target],
                edgecolor="black",
                linewidth=0.5,
                zorder=4,
            )
        null_row = ident_null[ident_null.target == target].iloc[0]
        accuracy = ident[ident.target == target].correct.mean()
        ax.text(
            i,
            0.98,
            f"ID={100*accuracy:.0f}%\nq={null_row.q_permutation:.4f}",
            ha="center",
            va="top",
            fontsize=9,
        )
    ax.set_xticks(x, [t.capitalize() for t in COLORS])
    ax.set_ylim(0, 1)
    ax.set_ylabel("REST1–REST2 covariance-profile correlation (Pearson r)")
    ax.set_title("B  Independent REST1 ↔ REST2 identification")
    ax.legend(
        handles=[
            Patch(facecolor=".3", alpha=0.85, label="Same person"),
            Patch(facecolor=".3", alpha=0.25, label="Different people"),
        ],
        frameon=False,
        loc="lower right",
    )

    # C: template-aligned embedding is descriptive.
    ax = axes[1, 0]
    markers = {"HCP-YA": "o", "AABC-V1": "^"}
    for cohort in ("HCP-YA", "AABC-V1"):
        for target in COLORS:
            q = subject[(subject.cohort == cohort) & (subject.target == target)]
            ax.scatter(
                q.gradient_1,
                q.gradient_2,
                s=28,
                alpha=0.42,
                color=COLORS[target],
                marker=markers[cohort],
            )
            ax.scatter(
                q.gradient_1.mean(),
                q.gradient_2.mean(),
                s=130,
                color=COLORS[target],
                marker=markers[cohort],
                edgecolor="black",
            )
    ax.set(
        xlabel="AABC-template-aligned connectivity gradient 1 (a.u.)",
        ylabel="Connectivity gradient 2 (a.u.)",
        title="C  Template-aligned target positions (descriptive)",
    )
    ax.text(
        0.02,
        0.98,
        "circle: HCP-YA   triangle: AABC V1\n" "Alignment standardizes orientation",
        transform=ax.transAxes,
        va="top",
        fontsize=9,
    )

    # D: retained at reduced visual weight because all tests are null and the
    # cohort contrast is inseparable from acquisition and age.
    ax = axes[1, 1]
    forest = tests[
        tests.outcome.isin(["matching_specificity", "gradient_eccentricity", "local_transition"])
    ].copy()
    y = np.arange(len(forest))
    ax.scatter(forest.cohen_d, y, c=[COLORS[t] for t in forest.target], s=45)
    ax.axvline(0, color=".4", lw=1)
    ax.set_yticks(y, [f"{r.target} · {r.outcome.replace('_',' ')}" for r in forest.itertuples()])
    ax.invert_yaxis()
    ax.set(
        xlabel="Cohen d (HCP-YA − AABC V1)",
        title="D  Exploratory cohort contrasts\n(age and acquisition confounded)",
    )
    for i, r in enumerate(forest.itertuples()):
        ax.text(r.cohen_d, i, f"  q={r.q_permutation:.3f}", va="center", fontsize=8)

    fig.suptitle(
        "Executive border targets show reproducible resting-state connectivity fingerprints",
        fontsize=15,
        weight="bold",
    )
    fig.savefig(output, dpi=300, bbox_inches="tight")
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def main():
    a = cli()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    parcel_axis = reference_parcels(a.parcel_reference_zip)
    archives = sorted(a.hcp_dir.glob("*_Rest3TRecommended.zip"))
    hcp_cache = a.output_dir / "hcp30_runwise_parcel_covariance.npz"
    if hcp_cache.exists():
        cached = np.load(hcp_cache, allow_pickle=True)
        hcp_matrices = cached["matrices"]
        hcp_meta = pd.DataFrame(
            {
                "subject": cached["subject"].astype(str),
                "run": cached["run"].astype(str),
            }
        )
        failures = (
            [
                {
                    "subject": "133928",
                    "run": "REST2_LR/REST2_RL",
                    "error": "Source ZIP CRC failure; valid REST1 runs retained.",
                }
            ]
            if len(hcp_meta) < 120
            else []
        )
        print(f"Reused {len(hcp_meta)} cached HCP run covariance matrices", flush=True)
    else:
        hcp_matrices, hcp_meta, failures = read_hcp(archives, parcel_axis)
        np.savez_compressed(
            hcp_cache,
            matrices=hcp_matrices,
            subject=hcp_meta.subject.to_numpy(),
            run=hcp_meta.run.to_numpy(),
            parcel_names=np.asarray(parcel_axis.name[:360], str),
        )
    aabc = np.load(a.aabc_npz, allow_pickle=True)
    aabc_ids = aabc["id_event"].astype(str)
    v1 = np.char.endswith(aabc_ids, "_V1")
    aabc_matrices = aabc["matrices"][v1]
    aabc_meta = pd.DataFrame(
        {
            "subject": [x.rsplit("_", 1)[0] for x in aabc_ids[v1]],
            "run": "V1",
        }
    )
    template = aabc["template_gradient"]
    areas = pd.read_csv(a.area_table).iloc[:360].copy()
    weights = pd.read_csv(a.weights, sep="\t")
    hcp_metrics, hcp_profiles = metrics(
        hcp_matrices,
        hcp_meta,
        template,
        parcel_axis,
        areas,
        weights,
        a.surface_dir,
        "HCP-YA",
    )
    aabc_metrics, aabc_profiles = metrics(
        aabc_matrices,
        aabc_meta,
        template,
        parcel_axis,
        areas,
        weights,
        a.surface_dir,
        "AABC-V1",
    )
    combined = pd.concat([hcp_metrics, aabc_metrics], ignore_index=True)
    combined.to_csv(a.output_dir / "matched_rest_metrics.tsv", sep="\t", index=False)
    rel = reliability(hcp_profiles)
    rel.to_csv(a.output_dir / "hcp_fingerprint_similarity.tsv", sep="\t", index=False)
    ident = identification(hcp_profiles)
    ident.to_csv(a.output_dir / "hcp_fingerprint_identification.tsv", sep="\t", index=False)
    ident_null = identification_null(ident, a.permutations, a.seed + 1)
    ident_null.to_csv(
        a.output_dir / "hcp_fingerprint_identification_null.tsv",
        sep="\t",
        index=False,
    )
    tests = cohort_tests(combined, a.permutations, a.seed)
    tests.to_csv(a.output_dir / "hcp_aabc_cohort_tests.tsv", sep="\t", index=False)
    make_figure(
        combined, tests, rel, ident, ident_null, a.output_dir / "figure_hcp_aabc_rest_gradients.png"
    )
    summary = {
        "hcp_subjects": int(hcp_meta.subject.nunique()),
        "hcp_runs": len(hcp_meta),
        "aabc_v1_subjects": int(aabc_meta.subject.nunique()),
        "failures": failures,
        "identification_accuracy": {
            target: float(g.correct.mean()) for target, g in ident.groupby("target")
        },
        "identification_design": (
            "REST1 queries were matched only to REST2 galleries and vice versa; "
            "queries lacking their true identity in the gallery were excluded. "
            "Chance was assessed by subject-label permutation preserving repeated runs."
        ),
        "comparability": (
            "Both cohorts use the same 360 parcels, target weights, gradient algorithm, "
            "AABC reference template, and within-matrix covariance standardization."
        ),
        "critical_caveat": (
            "Cohort is confounded with age, scanner, acquisition, and processing; "
            "HCP-YA versus AABC differences are not pure age effects."
        ),
    }
    (a.output_dir / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
