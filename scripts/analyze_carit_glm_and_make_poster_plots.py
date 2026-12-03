#!/usr/bin/env python3
"""Statistical validation and poster figures for the refined CARIT GLM."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
import nibabel as nib
import numpy as np
import pandas as pd
from scipy.stats import ttest_1samp
import statsmodels.formula.api as smf

COLORS = {
    "updating": "#c84c4c",
    "inhibition": "#287a55",
    "switching": "#346ab3",
}
ORDER = ["updating", "inhibition", "switching"]


def args():
    p = argparse.ArgumentParser()
    p.add_argument("--roi-table", type=Path, required=True)
    p.add_argument("--vertex-table", type=Path, required=True)
    p.add_argument("--assem-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    return p.parse_args()


def weighted_bilateral(d):
    x = d.copy()
    x["weighted_psc"] = x.psc_nogo_minus_go * x.n_vertices
    keep = [
        "subject",
        "visit",
        "id_event",
        "target",
        "time_years",
        "age_open",
        "sex",
        "study",
        "site",
        "Memory_Tr35_80y",
        "FluidIQ_Tr35_80y",
        "CrystIQ_Tr35_80y",
        "tlbx_fica_uncorrected_standard_score",
        "mean_relative_rms",
        "n_go_hit",
        "n_nogo_cr",
    ]
    agg = {c: (c, "first") for c in keep if c not in {"subject", "visit", "id_event", "target"}}
    agg.update(weighted_psc=("weighted_psc", "sum"), n_vertices=("n_vertices", "sum"))
    out = x.groupby(["subject", "visit", "id_event", "target"], as_index=False).agg(**agg)
    out["psc_nogo_minus_go"] = out.weighted_psc / out.n_vertices
    return out


def ci95(values):
    values = np.asarray(values, float)
    return 1.96 * np.nanstd(values, ddof=1) / np.sqrt(np.sum(np.isfinite(values)))


def main():
    a = args()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    roi = pd.read_csv(a.roi_table, sep="\t")
    roi["qc_pass"] = (
        (roi.mean_relative_rms <= 0.30)
        & (roi.n_go_hit >= 40)
        & (roi.n_nogo_cr >= 10)
        & (roi.design_rank == roi.design_columns)
        & (roi.design_condition_number < 1000)
    )
    bilateral = weighted_bilateral(roi.loc[roi.qc_pass])
    wide = bilateral.pivot(
        index=["subject", "visit", "id_event"], columns="target", values="psc_nogo_minus_go"
    ).reset_index()
    covariates = bilateral.drop_duplicates("id_event").drop(
        columns=["target", "psc_nogo_minus_go", "weighted_psc", "n_vertices"],
        errors="ignore",
    )
    wide = wide.merge(covariates, on=["subject", "visit", "id_event"], validate="one_to_one")
    wide["inhibition_specificity"] = wide.inhibition - (wide.updating + wide.switching) / 2
    wide.to_csv(a.output_dir / "carit_bilateral_qc_sessions.tsv", sep="\t", index=False)

    subject = bilateral.groupby(["subject", "target"], as_index=False).agg(
        psc=("psc_nogo_minus_go", "mean")
    )
    subject_wide = subject.pivot(index="subject", columns="target", values="psc")
    subject_wide["inhibition_specificity"] = (
        subject_wide.inhibition - (subject_wide.updating + subject_wide.switching) / 2
    )
    tests = []
    for target in ORDER:
        result = ttest_1samp(subject_wide[target], 0, nan_policy="omit")
        tests.append(
            {
                "contrast": f"{target} NoGo-Go versus zero",
                "mean_psc": subject_wide[target].mean(),
                "t": result.statistic,
                "df": result.df,
                "p": result.pvalue,
            }
        )
    result = ttest_1samp(subject_wide.inhibition_specificity, 0, nan_policy="omit")
    tests.append(
        {
            "contrast": "inhibition minus mean(updating,switching)",
            "mean_psc": subject_wide.inhibition_specificity.mean(),
            "t": result.statistic,
            "df": result.df,
            "p": result.pvalue,
        }
    )
    pd.DataFrame(tests).to_csv(a.output_dir / "carit_group_tests.tsv", sep="\t", index=False)

    # Longitudinal specificity model.
    wide["baseline_age"] = pd.to_numeric(
        wide.age_open.astype(str).str.extract(r"(\d+(?:\.\d+)?)", expand=False),
        errors="coerce",
    )
    v1_age = (
        wide.loc[wide.visit.eq("V1"), ["subject", "baseline_age"]]
        .drop_duplicates("subject")
        .rename(columns={"baseline_age": "age_v1"})
    )
    wide = wide.drop(columns="baseline_age").merge(v1_age, on="subject", how="left")
    wide["age_v1_c"] = wide.age_v1 - wide.age_v1.mean()
    wide["specificity_z"] = (
        wide.inhibition_specificity - wide.inhibition_specificity.mean()
    ) / wide.inhibition_specificity.std(ddof=1)
    model_formula = (
        "specificity_z ~ time_years * age_v1_c + C(sex) + C(study)" " + mean_relative_rms"
    )
    model_data = wide.dropna(subset=["specificity_z", "time_years", "age_v1_c", "sex", "study"])
    long_fit = smf.mixedlm(
        model_formula,
        model_data,
        groups=model_data["subject"],
    ).fit(reml=False, method="lbfgs", maxiter=500, disp=False)
    longitudinal_method = "random-intercept MixedLM"
    if float(np.asarray(long_fit.cov_re).max()) < 1e-6:
        long_fit = smf.ols(model_formula, model_data).fit(
            cov_type="cluster", cov_kwds={"groups": model_data["subject"]}
        )
        longitudinal_method = "OLS with subject-clustered SE (singular random-effect fallback)"
    ci = long_fit.conf_int()
    model_rows = [
        {
            "term": term,
            "estimate_std": long_fit.params[term],
            "se": long_fit.bse[term],
            "ci_low": ci.loc[term, 0],
            "ci_high": ci.loc[term, 1],
            "p": long_fit.pvalues[term],
        }
        for term in ("time_years", "age_v1_c", "time_years:age_v1_c")
    ]
    pd.DataFrame(model_rows).to_csv(
        a.output_dir / "carit_specificity_longitudinal_model.tsv", sep="\t", index=False
    )

    # Poster statistical figure.
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    ax = axes[0]
    for _, row in subject_wide.iterrows():
        ax.plot(range(3), row[ORDER], color="#bdb8bc", alpha=0.38, lw=0.8)
    for i, target in enumerate(ORDER):
        values = subject_wide[target]
        jitter = np.linspace(-0.055, 0.055, len(values))
        ax.scatter(i + jitter, values, s=15, alpha=0.48, color=COLORS[target])
        ax.errorbar(
            i,
            values.mean(),
            yerr=ci95(values),
            fmt="o",
            ms=8,
            color="#202020",
            capsize=4,
            lw=2,
            zorder=5,
        )
    ax.axhline(0, color=".35", lw=1)
    ax.set_xticks(range(3), [x.capitalize() for x in ORDER])
    ax.set_ylabel("NoGo correct rejection − Go hit (% signal)")
    ax.set_title("A  Subject-level task selectivity")

    ax = axes[1]
    specificity = subject_wide.inhibition_specificity.dropna().to_numpy()
    parts = ax.violinplot(specificity, positions=[0], widths=0.75, showextrema=False)
    for body in parts["bodies"]:
        body.set_facecolor("#722657")
        body.set_alpha(0.25)
    jitter = np.linspace(-0.12, 0.12, len(specificity))
    ax.scatter(jitter, specificity, color="#722657", s=25, alpha=0.72)
    ax.errorbar(
        0,
        specificity.mean(),
        yerr=ci95(specificity),
        fmt="o",
        color="#202020",
        ms=9,
        capsize=5,
        lw=2,
    )
    ax.axhline(0, color=".35", lw=1)
    ax.set_xlim(-0.7, 0.7)
    ax.set_xticks([0], ["Inhibition specificity"])
    ax.set_ylabel("Inhibition − mean(other targets), % signal")
    ax.set_title(f"B  Cross-facet specificity\n$t$={result.statistic:.2f}, p={result.pvalue:.3g}")

    ax = axes[2]
    for _, person in wide.groupby("subject"):
        person = person.sort_values("time_years")
        ax.plot(
            person.time_years, person.inhibition_specificity, color="#722657", alpha=0.18, lw=0.8
        )
    visit = (
        wide.groupby("visit", as_index=False)
        .agg(
            time=("time_years", "mean"),
            mean=("inhibition_specificity", "mean"),
            se=("inhibition_specificity", "sem"),
        )
        .sort_values("time")
    )
    ax.errorbar(
        visit.time, visit["mean"], yerr=visit.se, marker="o", color="#722657", lw=2.5, capsize=4
    )
    ax.axhline(0, color=".35", lw=1)
    ax.set_xlabel("Years from V1")
    ax.set_ylabel("Inhibition specificity (% signal)")
    ax.set_title("C  Longitudinal trajectories")
    fig.suptitle("Exact-vertex CARIT validation of refined MD-border targets", fontsize=16)
    fig.tight_layout()
    fig.savefig(a.output_dir / "poster_carit_task_validation.png", dpi=300)
    plt.close(fig)

    # Spatial figure: categorical masks on the standardized HCP fs_LR 32k
    # group-average inflated surface. Task response is intentionally shown in
    # the adjacent statistical figure instead of being conflated with anatomy.
    vertex = pd.read_csv(a.vertex_table, sep="\t")
    good_events = set(wide.id_event)
    vertex = vertex.loc[vertex.id_event.isin(good_events)]
    group_vertex = vertex[["target", "hemisphere", "vertex_32k"]].drop_duplicates()
    surface_dir = (
        a.assem_dir
        / "HCP_MD"
        / "CognitiveDemandContrasts"
        / "Q1-Q6_Related449"
        / "Q1-Q6_Related449"
        / "MNINonLinear"
        / "fsaverage_LR32k"
    )
    fig = plt.figure(figsize=(13, 6.6))
    views = [
        ("L", 180, "Left lateral"),
        ("L", 0, "Left medial"),
        ("R", 0, "Right lateral"),
        ("R", 180, "Right medial"),
    ]
    handles = []
    for panel, (hemi, azim, title) in enumerate(views, 1):
        surf = nib.load(
            surface_dir / f"Q1-Q6_Related449.{hemi}.inflated_MSMAll_2_d41_WRN_DeDrift"
            ".32k_fs_LR.surf.gii"
        )
        coords = np.asarray(surf.darrays[0].data)
        triangles = np.asarray(surf.darrays[1].data)
        ax = fig.add_subplot(2, 2, panel, projection="3d")
        ax.plot_trisurf(
            coords[:, 0],
            coords[:, 1],
            coords[:, 2],
            triangles=triangles,
            color="#c5c2bf",
            edgecolor="none",
            alpha=0.48,
            shade=True,
        )
        for target in ORDER:
            points = group_vertex.loc[
                group_vertex.target.eq(target) & group_vertex.hemisphere.eq(hemi)
            ]
            xyz = coords[points.vertex_32k.to_numpy(int)]
            scatter = ax.scatter(
                xyz[:, 0],
                xyz[:, 1],
                xyz[:, 2],
                c=COLORS[target],
                s=26,
                edgecolor="white",
                linewidth=0.35,
                depthshade=False,
                label=target.capitalize(),
            )
            if panel == 1:
                handles.append(scatter)
        ax.view_init(elev=8, azim=azim)
        ax.set_axis_off()
        ax.set_title(title, fontsize=11)
    fig.legend(
        handles,
        [x.capitalize() for x in ORDER],
        loc="lower center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, 0.015),
    )
    fig.suptitle(
        "Refined MD-interface ROIs on the HCP fs_LR 32k group-average surface",
        fontsize=15,
    )
    fig.text(
        0.5,
        0.93,
        "Bilateral 5-mm geodesic masks; colors identify executive-facet priors",
        ha="center",
        va="center",
        fontsize=10,
        color=".3",
    )
    fig.subplots_adjust(top=0.88, bottom=0.10, wspace=0.00, hspace=0.03)
    fig.savefig(
        a.output_dir / "poster_carit_spatial_exact_vertices.png", dpi=300, bbox_inches="tight"
    )
    plt.close(fig)

    summary = {
        "usable_sessions": int(wide.id_event.nunique()),
        "excluded_sessions": int(roi.id_event.nunique() - wide.id_event.nunique()),
        "subjects": int(wide.subject.nunique()),
        "primary_specificity_mean_psc": float(specificity.mean()),
        "primary_specificity_t": float(result.statistic),
        "primary_specificity_p": float(result.pvalue),
        "longitudinal_model": longitudinal_method,
        "longitudinal_model_converged": bool(getattr(long_fit, "converged", True)),
        "qc": "mean RMS <=0.30; >=40 Go hits; >=10 NoGo CR; full-rank design; condition number <1000",
    }
    (a.output_dir / "carit_poster_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
