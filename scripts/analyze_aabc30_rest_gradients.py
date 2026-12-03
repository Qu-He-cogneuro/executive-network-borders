#!/usr/bin/env python3
"""Parcel-level AABC rest fingerprints and longitudinal connectivity gradients.

Reads released covariance pconn files directly from ProcIDP ZIP archives.
Gradients use a 90%-sparsified covariance-profile cosine affinity followed by
diffusion embedding and orthogonal alignment to the V1 group template.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import warnings
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import pearsonr
from statsmodels.stats.multitest import multipletests

NETWORKS = ["Default", "Cingulo-Opercular", "Dorsal-attention"]
MATCH = {
    "updating": "Default",
    "inhibition": "Cingulo-Opercular",
    "switching": "Dorsal-attention",
}
COLORS = {"updating": "#D95F02", "inhibition": "#1B9E77", "switching": "#5E3C99"}
NET_COLORS = {
    "Default": "#B2182B",
    "Cingulo-Opercular": "#2166AC",
    "Dorsal-attention": "#4D9221",
    "Other": "#BDBDBD",
}
logging.getLogger("nibabel").setLevel(logging.ERROR)


def cli():
    p = argparse.ArgumentParser()
    p.add_argument("--archive-dir", type=Path, required=True)
    p.add_argument("--area-table", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--integrated-table", type=Path, required=True)
    p.add_argument("--surface-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    return p.parse_args()


def session_id(path):
    m = re.match(r"(HCA\d+)_(V\d+)_MR_ProcIDP\.zip", path.name)
    if not m:
        raise ValueError(path.name)
    return m.group(1), m.group(2), f"{m.group(1)}_{m.group(2)}"


def read_covariance(path):
    with zipfile.ZipFile(path) as zf:
        member = next(
            n
            for n in zf.namelist()
            if "rfMRI_REST/" in n and n.endswith("_with_Atlas_ROIs_cv.pconn.nii")
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            img = nib.Cifti2Image.from_bytes(zf.read(member))
        matrix = np.asarray(img.dataobj, dtype=np.float32)[:360, :360]
        axis = img.header.get_axis(0)
    return matrix, axis


def diffusion_gradient(connectivity, n_components=3):
    c = np.asarray(connectivity, float).copy()
    c = (c + c.T) / 2
    np.fill_diagonal(c, 0)
    x = np.zeros_like(c)
    for i, row in enumerate(c):
        positive = row[row > 0]
        if len(positive):
            threshold = np.percentile(positive, 90)
            x[i] = np.where(row >= threshold, row, 0)
    norm = np.linalg.norm(x, axis=1)
    affinity = x @ x.T
    affinity = np.divide(
        affinity,
        norm[:, None] * norm[None, :],
        out=np.zeros_like(affinity),
        where=(norm[:, None] * norm[None, :]) > 0,
    )
    affinity = np.clip(affinity, 0, None)
    np.fill_diagonal(affinity, 1)
    q = affinity.sum(1)
    kernel = affinity / np.sqrt(np.outer(q, q))
    degree = kernel.sum(1)
    symmetric = kernel / np.sqrt(np.outer(degree, degree))
    eigenvalues, eigenvectors = np.linalg.eigh(symmetric)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues, eigenvectors = eigenvalues[order], eigenvectors[:, order]
    # Exclude the stationary first eigenvector.
    values = eigenvalues[1 : n_components + 1]
    coordinates = eigenvectors[:, 1 : n_components + 1] * values
    return coordinates, values


def align_gradient(gradient, template):
    u, _, vt = np.linalg.svd(gradient.T @ template)
    return gradient @ (u @ vt)


def target_definitions(weights, parcel_names):
    lookup = {name: i for i, name in enumerate(parcel_names)}
    out = {}
    for target, group in weights.groupby("target"):
        pairs = [
            (lookup[p], float(w))
            for p, w in zip(group.parcel, group.overlap_vertices)
            if p in lookup
        ]
        out[target] = (
            np.array([p[0] for p in pairs], int),
            np.array([p[1] for p in pairs], float),
        )
    return out


def parcel_adjacency(parcel_axis, surface_dir):
    adjacency = np.zeros((360, 360), bool)
    for hemi, structure in [
        ("L", "CIFTI_STRUCTURE_CORTEX_LEFT"),
        ("R", "CIFTI_STRUCTURE_CORTEX_RIGHT"),
    ]:
        vertex_parcel = np.full(32492, -1, int)
        for parcel, vertices in enumerate(parcel_axis.vertices[:360]):
            if structure in vertices:
                vertex_parcel[np.asarray(vertices[structure], int)] = parcel
        candidates = sorted(surface_dir.glob(f"*.{hemi}.midthickness*.surf.gii"))
        if not candidates:
            candidates = sorted(surface_dir.glob(f"*.{hemi}.inflated*.surf.gii"))
        if not candidates:
            raise FileNotFoundError(f"No {hemi} surface in {surface_dir}")
        triangles = np.asarray(nib.load(candidates[0]).darrays[1].data, int)
        labels = vertex_parcel[triangles]
        for first, second in ((0, 1), (1, 2), (2, 0)):
            a, b = labels[:, first], labels[:, second]
            keep = (a >= 0) & (b >= 0) & (a != b)
            adjacency[a[keep], b[keep]] = True
            adjacency[b[keep], a[keep]] = True
    return adjacency


def weighted_mean(values, indices, weights):
    return np.average(values[indices], axis=0, weights=weights)


def mixed_models(data):
    outcomes = [
        "matching_specificity",
        "gradient_1",
        "gradient_2",
        "gradient_eccentricity",
        "local_transition",
        "matched_network_distance",
    ]
    rows = []
    formula = "y ~ time_years * baseline_age_c + C(sex) + C(study) + C(site)"
    for target in MATCH:
        for outcome in outcomes:
            x = (
                data[data.target.eq(target)]
                .dropna(
                    subset=[
                        outcome,
                        "time_years",
                        "baseline_age_c",
                        "sex",
                        "study",
                        "site",
                    ]
                )
                .copy()
            )
            x["raw"] = pd.to_numeric(x[outcome], errors="coerce")
            x["y"] = (x.raw - x.raw.mean()) / x.raw.std(ddof=1)
            try:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    fit = smf.mixedlm(formula, x, groups=x.id).fit(
                        reml=False, method="lbfgs", maxiter=500, disp=False
                    )
                ci = fit.conf_int()
                for term in ["time_years", "baseline_age_c", "time_years:baseline_age_c"]:
                    rows.append(
                        {
                            "target": target,
                            "outcome": outcome,
                            "term": term,
                            "estimate_std": fit.params[term],
                            "se": fit.bse[term],
                            "ci_low": ci.loc[term, 0],
                            "ci_high": ci.loc[term, 1],
                            "p": fit.pvalues[term],
                            "n_observations": int(fit.nobs),
                            "n_subjects": x.id.nunique(),
                            "converged": fit.converged,
                            "warnings": "; ".join(str(w.message) for w in caught),
                        }
                    )
            except Exception as exc:
                rows.append(
                    {
                        "target": target,
                        "outcome": outcome,
                        "term": "MODEL_FAILURE",
                        "warnings": repr(exc),
                    }
                )
    result = pd.DataFrame(rows)
    result["q_within_term"] = np.nan
    valid = result.term.ne("MODEL_FAILURE")
    for term, idx in result[valid].groupby("term").groups.items():
        result.loc[idx, "q_within_term"] = multipletests(result.loc[idx, "p"], method="fdr_bh")[1]
    return result, formula


def behavior_models(data):
    outcomes = [
        "matching_specificity",
        "gradient_eccentricity",
        "local_transition",
        "matched_network_distance",
    ]
    rows = []
    formula = (
        "behavior_z ~ brain_between + brain_within + time_years + baseline_age_c "
        "+ C(sex) + C(study) + C(site)"
    )
    for target in MATCH:
        for outcome in outcomes:
            x = (
                data[data.target.eq(target)]
                .dropna(
                    subset=[
                        outcome,
                        "matched_behavior",
                        "time_years",
                        "baseline_age_c",
                        "sex",
                        "study",
                        "site",
                    ]
                )
                .copy()
            )
            x["brain_z"] = (x[outcome] - x[outcome].mean()) / x[outcome].std(ddof=1)
            x["brain_between"] = x.groupby("id").brain_z.transform("mean")
            x["brain_within"] = x.brain_z - x.brain_between
            x["behavior_z"] = (
                x.matched_behavior - x.matched_behavior.mean()
            ) / x.matched_behavior.std(ddof=1)
            try:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    fit = smf.mixedlm(formula, x, groups=x.id).fit(
                        reml=False, method="lbfgs", maxiter=500, disp=False
                    )
                ci = fit.conf_int()
                for term in ["brain_between", "brain_within"]:
                    rows.append(
                        {
                            "target": target,
                            "outcome": outcome,
                            "term": term,
                            "estimate_std": fit.params[term],
                            "se": fit.bse[term],
                            "ci_low": ci.loc[term, 0],
                            "ci_high": ci.loc[term, 1],
                            "p": fit.pvalues[term],
                            "n_observations": int(fit.nobs),
                            "n_subjects": x.id.nunique(),
                            "converged": fit.converged,
                            "warnings": "; ".join(str(w.message) for w in caught),
                        }
                    )
            except Exception as exc:
                rows.append(
                    {
                        "target": target,
                        "outcome": outcome,
                        "term": "MODEL_FAILURE",
                        "warnings": repr(exc),
                    }
                )
    result = pd.DataFrame(rows)
    result["q_within_term"] = np.nan
    valid = result.term.ne("MODEL_FAILURE")
    for term, idx in result[valid].groupby("term").groups.items():
        result.loc[idx, "q_within_term"] = multipletests(result.loc[idx, "p"], method="fdr_bh")[1]
    return result, formula


def reliability(profiles, metadata):
    rows = []
    keys = list(profiles)
    for i, key1 in enumerate(keys):
        subject1, visit1, target1 = key1
        for key2 in keys[i + 1 :]:
            subject2, visit2, target2 = key2
            if target1 != target2 or visit1 == visit2:
                continue
            r = pearsonr(profiles[key1], profiles[key2]).statistic
            rows.append(
                {
                    "target": target1,
                    "subject_1": subject1,
                    "visit_1": visit1,
                    "subject_2": subject2,
                    "visit_2": visit2,
                    "same_subject": subject1 == subject2,
                    "profile_r": r,
                }
            )
    return pd.DataFrame(rows)


def fingerprint_identification(profiles):
    rows = []
    keys = list(profiles)
    for query in keys:
        subject, visit, target = query
        candidates = [key for key in keys if key[2] == target and key[1] != visit]
        scores = np.array(
            [pearsonr(profiles[query], profiles[candidate]).statistic for candidate in candidates]
        )
        best = candidates[int(np.nanargmax(scores))]
        same = scores[[c[0] == subject for c in candidates]]
        different = scores[[c[0] != subject for c in candidates]]
        rows.append(
            {
                "query_subject": subject,
                "query_visit": visit,
                "target": target,
                "identified_subject": best[0],
                "identified_visit": best[1],
                "correct_subject": best[0] == subject,
                "best_same_subject_r": np.nanmax(same) if len(same) else np.nan,
                "best_different_subject_r": np.nanmax(different),
                "identification_margin": (
                    np.nanmax(same) - np.nanmax(different) if len(same) else np.nan
                ),
            }
        )
    return pd.DataFrame(rows)


def poster_figure(data, template, areas, reliability_df, output):
    fig = plt.figure(figsize=(14, 9), constrained_layout=True)
    grid = fig.add_gridspec(2, 2)
    ax = fig.add_subplot(grid[0, 0])
    network_label = np.array(["Other"] * 360, object)
    for network in NETWORKS:
        hit = pd.to_numeric(areas[network], errors="coerce").fillna(0).to_numpy() > 0
        network_label[hit] = network
    for network in ["Other", *NETWORKS]:
        hit = network_label == network
        ax.scatter(
            template[hit, 0],
            template[hit, 1],
            s=15,
            c=NET_COLORS[network],
            alpha=0.72,
            label=network,
        )
    for target, group in data[data.visit.eq("V1")].groupby("target"):
        ax.scatter(
            group.gradient_1.mean(),
            group.gradient_2.mean(),
            marker="*",
            s=220,
            color=COLORS[target],
            edgecolor="black",
            label=target,
        )
    ax.set(
        xlabel="Gradient 1", ylabel="Gradient 2", title="A  V1 group connectivity-gradient space"
    )
    ax.legend(frameon=False, fontsize=8, ncol=2)

    ax = fig.add_subplot(grid[0, 1])
    heat = data.groupby(["target", "network"]).coupling.mean().unstack()
    display = heat.loc[list(MATCH), NETWORKS].to_numpy()
    im = ax.imshow(display, cmap="RdBu_r", aspect="auto")
    ax.set_xticks(range(3), ["DMN", "CON", "DAN"])
    ax.set_yticks(range(3), list(MATCH))
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{display[i, j]:.1f}", ha="center", va="center")
    ax.set_title("B  Mean resting covariance fingerprint")
    fig.colorbar(im, ax=ax, label="Released covariance", shrink=0.8)

    ax = fig.add_subplot(grid[1, 0])
    metric = data.drop_duplicates(["id_event", "target"])
    for target, group in metric.groupby("target"):
        for _, person in group.groupby("id"):
            person = person.sort_values("time_years")
            ax.plot(
                person.time_years, person.local_transition, color=COLORS[target], alpha=0.12, lw=0.7
            )
        visit = (
            group.groupby("visit", as_index=False)
            .agg(
                time=("time_years", "mean"),
                mean=("local_transition", "mean"),
                se=("local_transition", "sem"),
            )
            .sort_values("time")
        )
        ax.errorbar(
            visit.time,
            visit["mean"],
            yerr=visit.se,
            marker="o",
            color=COLORS[target],
            capsize=3,
            label=target,
        )
    ax.set(
        xlabel="Years from V1",
        ylabel="Local gradient transition strength",
        title="C  Longitudinal parcel-gradient transitions",
    )
    ax.legend(frameon=False)

    ax = fig.add_subplot(grid[1, 1])
    within = reliability_df[reliability_df.same_subject]
    between = reliability_df[~reliability_df.same_subject]
    plot_rows = []
    for target in MATCH:
        plot_rows.extend(
            [
                (target, "same participant", within[within.target.eq(target)].profile_r),
                (target, "different participants", between[between.target.eq(target)].profile_r),
            ]
        )
    positions, labels = [], []
    for i, (target, kind, values) in enumerate(plot_rows):
        pos = i
        positions.append(pos)
        labels.append(f"{target}\n{kind.split()[0]}")
        parts = ax.violinplot(values.dropna(), positions=[pos], widths=0.75, showextrema=False)
        for body in parts["bodies"]:
            body.set_facecolor(COLORS[target])
            body.set_alpha(0.35)
        ax.scatter(pos, values.mean(), color=COLORS[target], edgecolor="black", zorder=3)
    ax.set_xticks(positions, labels, rotation=20)
    ax.set_ylabel("Correlation of 360-parcel target profiles")
    ax.set_title("D  Visit-to-visit fingerprint similarity")
    fig.suptitle(
        "AABC dense longitudinal pilot · refined-target rest fingerprints and gradients",
        fontsize=16,
        weight="bold",
    )
    fig.savefig(output, dpi=300, bbox_inches="tight")
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def main():
    a = cli()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    archives = sorted(a.archive_dir.glob("*_MR_ProcIDP.zip"))
    matrices, metadata, failures, parcel_axis = [], [], [], None
    for number, archive in enumerate(archives, 1):
        subject, visit, id_event = session_id(archive)
        try:
            matrix, axis = read_covariance(archive)
            matrices.append(matrix)
            metadata.append({"id": subject, "visit": visit, "id_event": id_event})
            if parcel_axis is None:
                parcel_axis = axis
        except Exception as exc:
            failures.append({"archive": str(archive), "error": repr(exc)})
        if number % 20 == 0:
            print(f"Read {number}/{len(archives)} rest covariance archives", flush=True)
    matrices = np.asarray(matrices)
    meta = pd.DataFrame(metadata)
    parcel_names = np.asarray(parcel_axis.name[:360], str)
    areas = pd.read_csv(a.area_table).iloc[:360].copy()
    weights = pd.read_csv(a.weights, sep="\t")
    targets = target_definitions(weights, parcel_names)
    adjacency = parcel_adjacency(parcel_axis, a.surface_dir)
    network_masks = {
        n: pd.to_numeric(areas[n], errors="coerce").fillna(0).to_numpy() > 0 for n in NETWORKS
    }

    v1 = meta.visit.eq("V1").to_numpy()
    template, template_eigenvalues = diffusion_gradient(matrices[v1].mean(axis=0))
    rows, profiles = [], {}
    for index, (matrix, info) in enumerate(zip(matrices, metadata)):
        gradient, eigenvalues = diffusion_gradient(matrix)
        gradient = align_gradient(gradient, template)
        centroid = gradient.mean(axis=0)
        network_centroids = {n: gradient[m].mean(axis=0) for n, m in network_masks.items()}
        for target, (parcels, w) in targets.items():
            profile = weighted_mean(matrix, parcels, w)
            profiles[(info["id"], info["visit"], target)] = profile
            coordinate = weighted_mean(gradient, parcels, w)
            neighbor_values = []
            for parcel in parcels:
                neighbors = np.flatnonzero(adjacency[parcel])
                neighbor_values.extend(
                    np.linalg.norm(gradient[neighbors] - gradient[parcel], axis=1)
                )
            base = {
                **info,
                "target": target,
                "gradient_1": coordinate[0],
                "gradient_2": coordinate[1],
                "gradient_3": coordinate[2],
                "gradient_eccentricity": np.linalg.norm(coordinate - centroid),
                "local_transition": float(np.mean(neighbor_values)),
                "matched_network_distance": np.linalg.norm(
                    coordinate - network_centroids[MATCH[target]]
                ),
                "eigenvalue_1": eigenvalues[0],
                "eigenvalue_2": eigenvalues[1],
                "eigenvalue_3": eigenvalues[2],
            }
            coupling_values = {}
            for network, mask in network_masks.items():
                destination = mask.copy()
                destination[parcels] = False
                coupling_values[network] = float(
                    np.average(matrix[np.ix_(parcels, destination)].mean(axis=1), weights=w)
                )
                rows.append(
                    {
                        **base,
                        "network": network,
                        "coupling": coupling_values[network],
                    }
                )
            base["matching_specificity"] = coupling_values[MATCH[target]] - np.mean(
                [v for n, v in coupling_values.items() if n != MATCH[target]]
            )
            # Write specificity into all three network rows for easy model merge.
            for row in rows[-3:]:
                row["matching_specificity"] = base["matching_specificity"]
    long = pd.DataFrame(rows)
    integrated = pd.read_csv(a.integrated_table, sep="\t", low_memory=False)
    keep = [
        "id_event",
        "target",
        "time_years",
        "baseline_age_c",
        "sex",
        "study",
        "site",
        "matched_behavior",
        "matched_behavior_name",
    ]
    phenotype = integrated[keep].drop_duplicates(["id_event", "target"])
    long = long.merge(phenotype, on=["id_event", "target"], how="left", validate="many_to_one")
    long.to_csv(a.output_dir / "aabc30_rest_gradient_fingerprints.tsv", sep="\t", index=False)
    np.savez_compressed(
        a.output_dir / "aabc30_rest_covariance_and_template.npz",
        matrices=matrices,
        template_gradient=template,
        template_eigenvalues=template_eigenvalues,
        parcel_names=parcel_names,
        id_event=meta.id_event.to_numpy(),
    )
    reliability_df = reliability(profiles, metadata)
    reliability_df.to_csv(a.output_dir / "fingerprint_similarity.tsv", sep="\t", index=False)
    identification = fingerprint_identification(profiles)
    identification.to_csv(a.output_dir / "fingerprint_identification.tsv", sep="\t", index=False)
    unique = long.drop_duplicates(["id_event", "target"])
    longitudinal, formula = mixed_models(unique)
    longitudinal.to_csv(
        a.output_dir / "rest_gradient_longitudinal_models.tsv", sep="\t", index=False
    )
    behavior, behavior_formula = behavior_models(unique)
    behavior.to_csv(a.output_dir / "rest_gradient_behavior_models.tsv", sep="\t", index=False)
    poster_figure(
        long,
        template,
        areas,
        reliability_df,
        a.output_dir / "poster_aabc30_rest_gradients.png",
    )
    summary = {
        "archives_found": len(archives),
        "sessions": len(meta),
        "subjects": int(meta.id.nunique()),
        "failures": failures,
        "fingerprint_identification_accuracy": {
            target: float(group.correct_subject.mean())
            for target, group in identification.groupby("target")
        },
        "gradient_method": (
            "360 cortical parcels; positive covariance top 10% per row; cosine "
            "affinity; diffusion embedding; session alignment to V1 group template"
        ),
        "longitudinal_formula": formula,
        "behavior_formula": behavior_formula,
        "limitations": [
            "Released parcel products do not support vertex-level gradients.",
            "Rest is concatenated; split-run reliability cannot be estimated.",
            "n=30 longitudinal models are exploratory.",
        ],
    }
    (a.output_dir / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
