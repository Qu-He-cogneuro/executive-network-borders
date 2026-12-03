#!/usr/bin/env python3
"""AABC refined-target structural, behavioral, and multimodal convergence analysis."""

from __future__ import annotations

import argparse
import csv
import io
import json
import warnings
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import pearsonr, spearmanr
from statsmodels.stats.multitest import multipletests

BEHAVIOR = {
    "updating": "tlbx_lswm_uncorrected_standard_score",
    "inhibition": "tlbx_fica_uncorrected_standard_score",
    "switching": "tlbx_dccs_uncorrected_standard_score",
}
BEHAVIOR_LABEL = {
    "updating": "List Sorting working memory",
    "inhibition": "Flanker inhibition/attention",
    "switching": "DCCS switching",
}
EXTRA_BEHAVIOR = [
    "Memory_Tr35_80y",
    "FluidIQ_Tr35_80y",
    "CrystIQ_Tr35_80y",
]
STRUCT_FILES = {
    "thickness": "Cortical_Areal_Thicknesses.csv",
    "myelin": "Cortical_Areal_Myelin.csv",
    "surface_area": "Cortical_Areal_Surface_Areas.csv",
    "volume": "Cortical_Areal_Volumes.csv",
}
FUNCTIONAL = {
    "CARIT amplitude": "carit_amplitude",
    "CARIT full specificity": "carit_full_specificity",
    "CARIT partial specificity": "carit_partial_specificity",
    "Rest amplitude": "rest_amplitude",
    "Rest full specificity": "rest_full_specificity",
    "Rest partial specificity": "rest_partial_specificity",
    "CBF": "cbf_pvcorr",
    "ATT": "att_pvcorr",
}
STRUCTURAL = {
    "Thickness": "thickness",
    "Myelin proxy": "myelin",
    "Surface area": "surface_area",
    "Volume": "volume",
}


def cli():
    p = argparse.ArgumentParser()
    p.add_argument("--metrics", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--phenotypes", type=Path, required=True)
    p.add_argument("--structural-zip", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    return p.parse_args()


def phenotype_table(path):
    wanted = [
        "id_event",
        "id",
        "event",
        "study",
        "days_from_V1",
        "age_open",
        "sex",
        "site",
        *BEHAVIOR.values(),
        *EXTRA_BEHAVIOR,
    ]
    with path.open(encoding="utf-8-sig", newline="") as f:
        headers = next(csv.reader(f))
    mapping = {h.split(" - ", 1)[0]: h for h in headers}
    d = pd.read_csv(path, usecols=[mapping[x] for x in wanted], low_memory=False)
    return d.rename(columns={mapping[x]: x for x in wanted})


def load_structural(zip_path, weights):
    definitions = {
        target: (g.parcel.tolist(), g.overlap_vertices.to_numpy(float))
        for target, g in weights.groupby("target")
    }
    frames = []
    with zipfile.ZipFile(zip_path) as zf:
        for metric, filename in STRUCT_FILES.items():
            member = f"AABC_Release2_StructuralIDPs/{filename}"
            raw = pd.read_csv(io.BytesIO(zf.read(member)), low_memory=False)
            raw = raw.rename(columns={raw.columns[0]: "id_event"}).set_index("id_event")
            for target, (parcels, weight) in definitions.items():
                available = [(p, w) for p, w in zip(parcels, weight) if p in raw.columns]
                names, w = zip(*available)
                value = raw[list(names)].mul(np.asarray(w), axis=1).sum(axis=1) / np.sum(w)
                frames.append(
                    pd.DataFrame(
                        {
                            "id_event": value.index,
                            "target": target,
                            metric: value.values,
                        }
                    )
                )
        aseg = pd.read_csv(
            io.BytesIO(zf.read("AABC_Release2_StructuralIDPs/asegstats.csv")),
            usecols=["Session", "EstimatedTotalIntraCranialVol"],
        )
    aseg["id_event"] = aseg.Session.str.replace(r"_MR$", "", regex=True)
    combined = pd.concat(frames, ignore_index=True)
    combined = combined.groupby(["id_event", "target"], as_index=False).first()
    return combined.merge(
        aseg[["id_event", "EstimatedTotalIntraCranialVol"]].rename(
            columns={"EstimatedTotalIntraCranialVol": "etiv"}
        ),
        on="id_event",
        how="left",
        validate="many_to_one",
    )


def add_age_and_behavior(d):
    d["age_numeric"] = pd.to_numeric(
        d.age_open.astype(str).str.extract(r"(\d+(?:\.\d+)?)", expand=False),
        errors="coerce",
    )
    baseline = (
        d[d.event.eq("V1")][["id", "age_numeric"]]
        .drop_duplicates("id")
        .rename(columns={"age_numeric": "baseline_age"})
    )
    d = d.merge(baseline, on="id", how="left", validate="many_to_one")
    d["baseline_age_c"] = d.baseline_age - d.baseline_age.mean()
    d["time_years"] = pd.to_numeric(d.days_from_V1, errors="coerce") / 365.25
    d["etiv_z"] = (d.etiv - d.etiv.mean()) / d.etiv.std(ddof=1)
    d["matched_behavior"] = np.nan
    d["matched_behavior_name"] = ""
    for target, column in BEHAVIOR.items():
        hit = d.target.eq(target)
        d.loc[hit, "matched_behavior"] = pd.to_numeric(d.loc[hit, column], errors="coerce")
        d.loc[hit, "matched_behavior_name"] = BEHAVIOR_LABEL[target]
    return d


def mixed_models(d):
    measures = {**FUNCTIONAL, **STRUCTURAL}
    rows = []
    formula = (
        "behavior_z ~ time_years * baseline_age_c + brain_between + brain_within "
        "+ brain_within:baseline_age_c + C(sex) + C(study) + C(site)"
        " + etiv_z"
    )
    for target in BEHAVIOR:
        for label, measure in measures.items():
            x = d[d.target.eq(target)].copy()
            x["brain_raw"] = pd.to_numeric(x[measure], errors="coerce")
            x["behavior_raw"] = pd.to_numeric(x.matched_behavior, errors="coerce")
            x = x.dropna(
                subset=[
                    "brain_raw",
                    "behavior_raw",
                    "time_years",
                    "baseline_age",
                    "sex",
                    "study",
                    "site",
                ]
            )
            if len(x) < 100:
                continue
            x["brain_z"] = (x.brain_raw - x.brain_raw.mean()) / x.brain_raw.std(ddof=1)
            x["behavior_z"] = (x.behavior_raw - x.behavior_raw.mean()) / x.behavior_raw.std(ddof=1)
            x["brain_between"] = x.groupby("id").brain_z.transform("mean")
            x["brain_within"] = x.brain_z - x.brain_between
            try:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    fit = smf.mixedlm(formula, x, groups=x.id).fit(
                        reml=False, method="lbfgs", maxiter=500, disp=False
                    )
                ci = fit.conf_int()
                for term in (
                    "brain_between",
                    "brain_within",
                    "brain_within:baseline_age_c",
                    "time_years",
                    "baseline_age_c",
                ):
                    rows.append(
                        {
                            "target": target,
                            "behavior": BEHAVIOR_LABEL[target],
                            "measure_label": label,
                            "measure": measure,
                            "term": term,
                            "estimate_std": float(fit.params[term]),
                            "se": float(fit.bse[term]),
                            "ci_low": float(ci.loc[term, 0]),
                            "ci_high": float(ci.loc[term, 1]),
                            "p": float(fit.pvalues[term]),
                            "n_observations": int(fit.nobs),
                            "n_subjects": int(x.id.nunique()),
                            "converged": bool(fit.converged),
                            "warnings": "; ".join(str(w.message) for w in caught),
                        }
                    )
            except Exception as exc:
                rows.append(
                    {
                        "target": target,
                        "behavior": BEHAVIOR_LABEL[target],
                        "measure_label": label,
                        "measure": measure,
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


def structural_aging_models(d):
    rows = []
    formula = "y ~ time_years * baseline_age_c + etiv_z + C(sex) + C(study) + C(site)"
    for target in BEHAVIOR:
        for label, measure in STRUCTURAL.items():
            x = d[d.target.eq(target)].copy()
            x["raw"] = pd.to_numeric(x[measure], errors="coerce")
            x = x.dropna(
                subset=[
                    "raw",
                    "time_years",
                    "baseline_age",
                    "etiv_z",
                    "sex",
                    "study",
                    "site",
                ]
            )
            x["y"] = (x.raw - x.raw.mean()) / x.raw.std(ddof=1)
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
                        "measure_label": label,
                        "measure": measure,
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
    result = pd.DataFrame(rows)
    result["q_within_term"] = np.nan
    for term, idx in result.groupby("term").groups.items():
        result.loc[idx, "q_within_term"] = multipletests(result.loc[idx, "p"], method="fdr_bh")[1]
    return result, formula


def residualize(frame, columns):
    cov = pd.get_dummies(
        frame[["baseline_age_c", "etiv_z", "sex", "study", "site"]],
        columns=["sex", "study", "site"],
        drop_first=True,
        dtype=float,
    )
    cov.insert(0, "intercept", 1.0)
    x = cov.to_numpy(float)
    output = pd.DataFrame(index=frame.index)
    for column in columns:
        y = pd.to_numeric(frame[column], errors="coerce")
        keep = y.notna() & np.isfinite(x).all(axis=1)
        residual = pd.Series(np.nan, index=frame.index)
        beta = np.linalg.pinv(x[keep]) @ y[keep].to_numpy(float)
        values = y[keep].to_numpy(float) - x[keep] @ beta
        residual.loc[keep] = (values - values.mean()) / values.std(ddof=1)
        output[column] = residual
    return output


def first_pc(data):
    complete = data.dropna()
    u, s, vt = np.linalg.svd(complete.to_numpy(float), full_matrices=False)
    score = pd.Series(u[:, 0] * s[0], index=complete.index)
    load = pd.Series(vt[0], index=complete.columns)
    # Stable orientation: most features should load positively.
    if load.sum() < 0:
        score, load = -score, -load
    variance = float(s[0] ** 2 / np.sum(s**2))
    return score, load, variance


def convergence(d, bootstrap_replicates=500, seed=20260728):
    rng = np.random.default_rng(seed)
    rows, loadings, matrices = [], [], {}
    behavior_cols = list(BEHAVIOR.values()) + EXTRA_BEHAVIOR
    function_cols = list(FUNCTIONAL.values())
    structure_cols = list(STRUCTURAL.values())
    all_cols = function_cols + structure_cols + behavior_cols
    for target in BEHAVIOR:
        base = d[d.target.eq(target) & d.event.eq("V1")].copy()
        residual = residualize(base, all_cols)
        matrices[target] = residual.corr(method="spearman")
        block_scores = {}
        block_loadings = {}
        for block, cols in {
            "functional": function_cols,
            "structural": structure_cols,
            "behavioral": behavior_cols,
        }.items():
            score, loading, variance = first_pc(residual[cols])
            block_scores[block] = score
            block_loadings[block] = loading
            for feature, value in loading.items():
                loadings.append(
                    {
                        "target": target,
                        "block": block,
                        "feature": feature,
                        "pc1_loading": value,
                        "pc1_variance_explained": variance,
                        "n_complete": len(score),
                    }
                )
        for first, second in [
            ("functional", "structural"),
            ("functional", "behavioral"),
            ("structural", "behavioral"),
        ]:
            pair = pd.concat([block_scores[first], block_scores[second]], axis=1).dropna()
            pair.columns = ["x", "y"]
            r, p = pearsonr(pair.x, pair.y)
            z = np.arctanh(np.clip(r, -0.999999, 0.999999))
            se = 1 / np.sqrt(len(pair) - 3)
            # Refit both PCs in each subject-level bootstrap resample and align
            # their arbitrary signs to the full-sample loading vectors.
            cols_first = {
                "functional": function_cols,
                "structural": structure_cols,
                "behavioral": behavior_cols,
            }[first]
            cols_second = {
                "functional": function_cols,
                "structural": structure_cols,
                "behavioral": behavior_cols,
            }[second]
            first_array = residual[cols_first].to_numpy(float)
            second_array = residual[cols_second].to_numpy(float)
            boot_r, congruence_first, congruence_second = [], [], []
            for _ in range(bootstrap_replicates):
                take = rng.integers(0, len(residual), len(residual))
                scores = []
                congruences = []
                for array, original_loading in [
                    (first_array, block_loadings[first].to_numpy(float)),
                    (second_array, block_loadings[second].to_numpy(float)),
                ]:
                    sampled = array[take]
                    complete = np.isfinite(sampled).all(axis=1)
                    score_b = np.full(len(take), np.nan)
                    if complete.sum() < sampled.shape[1] + 3:
                        scores.append(score_b)
                        congruences.append(np.nan)
                        continue
                    u_b, s_b, vt_b = np.linalg.svd(sampled[complete], full_matrices=False)
                    loading_b = vt_b[0]
                    if np.dot(loading_b, original_loading) < 0:
                        loading_b = -loading_b
                        u_b[:, 0] = -u_b[:, 0]
                    score_b[complete] = u_b[:, 0] * s_b[0]
                    scores.append(score_b)
                    congruences.append(float(np.dot(loading_b, original_loading)))
                keep = np.isfinite(scores[0]) & np.isfinite(scores[1])
                if keep.sum() > 3:
                    boot_r.append(pearsonr(scores[0][keep], scores[1][keep]).statistic)
                    congruence_first.append(congruences[0])
                    congruence_second.append(congruences[1])
            boot_r = np.asarray(boot_r)
            rows.append(
                {
                    "target": target,
                    "block_1": first,
                    "block_2": second,
                    "r": r,
                    "ci_low": np.tanh(z - 1.96 * se),
                    "ci_high": np.tanh(z + 1.96 * se),
                    "p": p,
                    "n": len(pair),
                    "bootstrap_ci_low": np.quantile(boot_r, 0.025),
                    "bootstrap_ci_high": np.quantile(boot_r, 0.975),
                    "bootstrap_replicates": len(boot_r),
                    "loading_congruence_1_median": np.nanmedian(congruence_first),
                    "loading_congruence_2_median": np.nanmedian(congruence_second),
                }
            )
    scores = pd.DataFrame(rows)
    scores["q_fdr"] = multipletests(scores.p, method="fdr_bh")[1]
    return scores, pd.DataFrame(loadings), matrices


def make_figure(models, convergence_scores, matrices, output):
    fig = plt.figure(figsize=(15, 10), constrained_layout=True)
    grid = fig.add_gridspec(2, 2, height_ratios=[1.1, 1])
    ax = fig.add_subplot(grid[0, 0])
    matrix = matrices["inhibition"]
    labels = [
        "carit_amplitude",
        "carit_partial_specificity",
        "rest_amplitude",
        "rest_partial_specificity",
        "cbf_pvcorr",
        "att_pvcorr",
        "thickness",
        "myelin",
        "tlbx_fica_uncorrected_standard_score",
        "FluidIQ_Tr35_80y",
    ]
    short = [
        "CARIT BOLD amp.",
        "CARIT FC specificity",
        "Rest BOLD amp.",
        "Rest FC specificity",
        "CBF",
        "ATT",
        "Thickness",
        "T1w/T2w",
        "Flanker score",
        "Fluid-IQ score",
    ]
    shown = matrix.loc[labels, labels].to_numpy()
    image = ax.imshow(shown, cmap="RdBu_r", vmin=-0.45, vmax=0.45)
    ax.set_xticks(range(len(short)), short, rotation=45, ha="right")
    ax.set_yticks(range(len(short)), short)
    ax.set_title(
        "A  Representative baseline correlation matrix · inhibition\n"
        "(updating and switching matrices reported separately)"
    )
    fig.colorbar(
        image,
        ax=ax,
        label="Covariate-adjusted Spearman r",
        shrink=0.8,
    )

    ax = fig.add_subplot(grid[0, 1])
    conv = convergence_scores.copy()
    conv["pair"] = conv.block_1.str[0].str.upper() + "–" + conv.block_2.str[0].str.upper()
    targets = list(BEHAVIOR)
    x = np.arange(3)
    width = 0.24
    colors = {"updating": "#D95F02", "inhibition": "#1B9E77", "switching": "#5E3C99"}
    for j, target in enumerate(targets):
        part = conv[conv.target.eq(target)].set_index("pair").loc[["F–S", "F–B", "S–B"]]
        xpos = x + (j - 1) * width
        ax.bar(xpos, part.r, width, label=target, color=colors[target], alpha=0.88)
        ax.errorbar(
            xpos,
            part.r,
            yerr=[part.r - part.bootstrap_ci_low, part.bootstrap_ci_high - part.r],
            fmt="none",
            ecolor=".2",
            capsize=2,
            lw=1,
        )
        significant = part.q_fdr.to_numpy() < 0.05
        ax.scatter(
            xpos[significant],
            part.r.to_numpy()[significant],
            s=58,
            facecolors="none",
            edgecolors=".1",
            linewidth=1.2,
            zorder=4,
        )
    ax.axhline(0, color=".4", lw=0.8)
    ax.set_xticks(
        x, ["Functional–structural", "Functional–behavioral", "Structural–behavioral"], rotation=12
    )
    ax.set_ylabel("Pearson r: modality-specific PC1 scores")
    ax.set_title("B  No single multimodal executive-control axis")
    target_legend = ax.legend(frameon=False)
    ax.add_artist(target_legend)
    ax.legend(
        handles=[
            Line2D(
                [0],
                [0],
                marker="o",
                markerfacecolor="none",
                markeredgecolor=".1",
                linestyle="none",
                label="FDR q < 0.05",
                markersize=8,
            )
        ],
        frameon=False,
        loc="lower left",
    )
    ax.text(
        0.99,
        0.02,
        "Behavioral PC1: six cognitive scores\n" "Error bars: 95% PC-refitting bootstrap CI",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.5,
    )

    for panel_idx, (term, title) in enumerate(
        [
            ("brain_between", "C  Between-person brain–behavior associations"),
            ("brain_within", "D  Within-person brain–behavior associations"),
        ]
    ):
        ax = fig.add_subplot(grid[1, panel_idx])
        part = models[models.term.eq(term)].copy()
        order = list(FUNCTIONAL) + list(STRUCTURAL)
        y = np.arange(len(order))
        offsets = [-0.22, 0, 0.22]
        for off, target in zip(offsets, targets):
            q = part[part.target.eq(target)].set_index("measure_label").loc[order]
            ax.errorbar(
                q.estimate_std,
                y + off,
                xerr=[q.estimate_std - q.ci_low, q.ci_high - q.estimate_std],
                fmt="o",
                ms=4,
                capsize=2,
                color=colors[target],
                label=target,
            )
            significant = q.q_within_term < 0.05
            ax.scatter(
                q.loc[significant, "estimate_std"],
                y[significant.to_numpy()] + off,
                s=48,
                facecolors="none",
                edgecolors=colors[target],
                linewidth=1.5,
            )
        ax.axvline(0, color=".35", lw=1)
        display_order = [
            "T1w/T2w ratio (descriptive)" if label == "Myelin proxy" else label for label in order
        ]
        ax.set_yticks(y, display_order)
        ax.invert_yaxis()
        ax.set_xlabel("Standardized β predicting behavioral PC1 (95% CI)")
        ax.set_title(title)
        if panel_idx == 1:
            ax.legend(frameon=False, fontsize=9)
    fig.suptitle(
        "AABC refined border targets · multimodal convergence and matched EF behavior",
        fontsize=16,
        weight="bold",
    )
    fig.text(
        0.5,
        -0.015,
        "BOLD amp. = parcelwise fMRI amplitude; FC specificity = covariance with "
        "the target-matched network relative to comparison networks; "
        "CBF = cerebral blood flow; ATT = arterial transit time.",
        ha="center",
        fontsize=9,
    )
    fig.savefig(output, dpi=300, bbox_inches="tight")
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def make_structural_figure(models, output):
    colors = {"updating": "#D95F02", "inhibition": "#1B9E77", "switching": "#5E3C99"}
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), constrained_layout=True)
    order = list(STRUCTURAL)
    for ax, (term, title) in zip(
        axes,
        [
            ("baseline_age_c", "A  Cross-sectional baseline age"),
            ("time_years", "B  Within-person longitudinal change"),
        ],
    ):
        panel = models[models.term.eq(term)]
        y = np.arange(len(order))
        for off, target in zip([-0.20, 0, 0.20], BEHAVIOR):
            q = panel[panel.target.eq(target)].set_index("measure_label").loc[order]
            ax.errorbar(
                q.estimate_std,
                y + off,
                xerr=[q.estimate_std - q.ci_low, q.ci_high - q.estimate_std],
                fmt="o",
                color=colors[target],
                capsize=2,
                label=target,
            )
            sig = q.q_within_term < 0.05
            ax.scatter(
                q.loc[sig, "estimate_std"],
                y[sig.to_numpy()] + off,
                s=58,
                facecolors="none",
                edgecolors=colors[target],
                linewidth=1.5,
            )
        ax.axvline(0, color=".35", lw=1)
        ax.set_yticks(y, order)
        ax.invert_yaxis()
        ax.set_xlabel("Standardized estimate per year (95% CI)")
        ax.set_title(title, weight="bold")
    axes[1].legend(frameon=False)
    fig.suptitle(
        "Refined-target cortical structure across aging · AABC Release 2",
        fontsize=15,
        weight="bold",
    )
    fig.savefig(output, dpi=300, bbox_inches="tight")
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def main():
    a = cli()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    metrics = pd.read_csv(a.metrics, sep="\t", low_memory=False)
    # Remove phenotype columns already present so the expanded phenotype table
    # remains the single source of truth.
    drop = [
        c
        for c in [
            "id",
            "event",
            "study",
            "days_from_V1",
            "age_open",
            "sex",
            "site",
            *EXTRA_BEHAVIOR,
        ]
        if c in metrics
    ]
    metrics = metrics.drop(columns=drop)
    pheno = phenotype_table(a.phenotypes)
    weights = pd.read_csv(a.weights, sep="\t")
    structural = load_structural(a.structural_zip, weights)
    merged = metrics.merge(structural, on=["id_event", "target"], how="left", validate="one_to_one")
    merged = merged.merge(pheno, on="id_event", how="left", validate="many_to_one")
    merged = add_age_and_behavior(merged)
    merged.to_csv(a.output_dir / "aabc_multimodal_target_dataset.tsv", sep="\t", index=False)

    models, formula = mixed_models(merged)
    models.to_csv(a.output_dir / "matched_behavior_mixed_models.tsv", sep="\t", index=False)
    structural_models, structural_formula = structural_aging_models(merged)
    structural_models.to_csv(
        a.output_dir / "structural_longitudinal_models.tsv", sep="\t", index=False
    )
    conv, loadings, matrices = convergence(merged)
    conv.to_csv(a.output_dir / "modality_pc_convergence.tsv", sep="\t", index=False)
    loadings.to_csv(a.output_dir / "modality_pc_loadings.tsv", sep="\t", index=False)
    for target, matrix in matrices.items():
        matrix.to_csv(a.output_dir / f"{target}_adjusted_baseline_correlations.tsv", sep="\t")
    make_figure(
        models,
        conv,
        matrices,
        a.output_dir / "poster_multimodal_behavior_structure.png",
    )
    make_structural_figure(structural_models, a.output_dir / "poster_structural_aging.png")
    summary = {
        "rows": len(merged),
        "subjects": int(merged.id.nunique()),
        "sessions": int(merged.id_event.nunique()),
        "mixed_model_formula": formula,
        "structural_aging_formula": structural_formula,
        "multiple_testing": (
            "BH-FDR across 36 target-measure models separately for each coefficient"
        ),
        "convergence": (
            "V1 features residualized for baseline age, eTIV, sex, study, and site; "
            "PC1 fitted separately per modality block; block-score correlations FDR-corrected"
        ),
    }
    (a.output_dir / "analysis_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
