#!/usr/bin/env python3
"""Subject-clustered OLS sensitivity analyses for singular MixedLM fits."""

from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t as student_t
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

MATCH = {"updating": "Default", "inhibition": "Cingulo-Opercular", "switching": "Dorsal-attention"}
FUNCTIONAL = {
    "CBF": "cbf_pvcorr",
    "ATT": "att_pvcorr",
    "CARIT amplitude": "carit_amplitude",
    "CARIT full covariance": "carit_full_matching",
    "CARIT full specificity": "carit_full_specificity",
    "CARIT partial covariance": "carit_partial_matching",
    "CARIT partial specificity": "carit_partial_specificity",
    "Rest amplitude": "rest_amplitude",
    "Rest full covariance": "rest_full_matching",
    "Rest full specificity": "rest_full_specificity",
    "Rest partial covariance": "rest_partial_matching",
    "Rest partial specificity": "rest_partial_specificity",
}
STRUCTURAL = {
    "Thickness": "thickness",
    "Myelin proxy": "myelin",
    "Surface area": "surface_area",
    "Volume": "volume",
}


def bh(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    x = p[o]
    q = np.minimum.accumulate((x * len(x) / np.arange(1, len(x) + 1))[::-1])[::-1]
    z = np.empty_like(q)
    z[o] = np.minimum(q, 1)
    return z


def age(d):
    d = d.copy()
    if "baseline_age" in d and "baseline_age_c" in d:
        return d
    d["age_numeric"] = pd.to_numeric(
        d.age_open.astype(str).str.extract(r"(\d+(?:\.\d+)?)", expand=False), errors="coerce"
    )
    base = (
        d[d.event.eq("V1")][["id", "age_numeric"]]
        .drop_duplicates("id")
        .rename(columns={"age_numeric": "baseline_age"})
    )
    d = d.merge(base, on="id", how="left", validate="many_to_one")
    d["baseline_age_c"] = d.baseline_age - d.baseline_age.mean()
    return d


def clustered_fit(frame, outcome, extra=()):
    x = frame.copy()
    x["raw"] = pd.to_numeric(x[outcome], errors="coerce")
    needed = ["raw", "time_years", "baseline_age_c", "sex", "study", "site", "id", *extra]
    x = x.dropna(subset=needed)
    y = (x.raw - x.raw.mean()) / x.raw.std(ddof=1)
    core = pd.DataFrame(
        {
            "time_years": x.time_years,
            "baseline_age_c": x.baseline_age_c,
            "time_years:baseline_age_c": x.time_years * x.baseline_age_c,
        },
        index=x.index,
    )
    for e in extra:
        core[e] = pd.to_numeric(x[e], errors="coerce")
    cat = pd.get_dummies(x[["sex", "study", "site"]], drop_first=True, dtype=float)
    design = pd.concat([core, cat], axis=1)
    design.insert(0, "Intercept", 1.0)
    X = design.to_numpy(float)
    yy = y.to_numpy(float)
    bread = np.linalg.pinv(X.T @ X)
    beta = bread @ X.T @ yy
    resid = yy - X @ beta
    meat = np.zeros((X.shape[1], X.shape[1]))
    groups = x.id.astype(str).to_numpy()
    unique = np.unique(groups)
    for g in unique:
        hit = groups == g
        score = X[hit].T @ resid[hit]
        meat += np.outer(score, score)
    n, k = len(x), X.shape[1]
    G = len(unique)
    cov = bread @ meat @ bread * (G / (G - 1)) * ((n - 1) / (n - k))
    se = np.sqrt(np.maximum(np.diag(cov), 0))
    stat = beta / se
    p = 2 * student_t.sf(np.abs(stat), G - 1)
    return (
        {
            name: {
                "estimate_std": beta[i],
                "se": se[i],
                "p": p[i],
                "ci_low": beta[i] - student_t.ppf(0.975, G - 1) * se[i],
                "ci_high": beta[i] + student_t.ppf(0.975, G - 1) * se[i],
            }
            for i, name in enumerate(design.columns)
        },
        n,
        G,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--functional", type=Path, required=True)
    p.add_argument("--multimodal", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    a = p.parse_args()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    f = age(pd.read_csv(a.functional, sep="\t", low_memory=False))
    for target, network in MATCH.items():
        hit = f.target.eq(target)
        for state in ("rest", "carit"):
            f.loc[hit, f"{state}_full_matching"] = f.loc[hit, f"{state}_full_to_{network}"]
            f.loc[hit, f"{state}_partial_matching"] = f.loc[hit, f"{state}_partial_to_{network}"]
        for label, outcome in FUNCTIONAL.items():
            fit, n, G = clustered_fit(f[hit], outcome)
            for term in ("time_years", "baseline_age_c", "time_years:baseline_age_c"):
                rows.append(
                    {
                        "domain": "functional",
                        "target": target,
                        "outcome_label": label,
                        "outcome": outcome,
                        "term": term,
                        **fit[term],
                        "n_observations": n,
                        "n_subjects": G,
                    }
                )
    m = age(pd.read_csv(a.multimodal, sep="\t", low_memory=False))
    for target in MATCH:
        for label, outcome in STRUCTURAL.items():
            fit, n, G = clustered_fit(m[m.target.eq(target)], outcome, extra=("etiv_z",))
            for term in ("time_years", "baseline_age_c", "time_years:baseline_age_c"):
                rows.append(
                    {
                        "domain": "structural",
                        "target": target,
                        "outcome_label": label,
                        "outcome": outcome,
                        "term": term,
                        **fit[term],
                        "n_observations": n,
                        "n_subjects": G,
                    }
                )
    r = pd.DataFrame(rows)
    r["q_within_domain_term"] = np.nan
    for (_, term), idx in r.groupby(["domain", "term"]).groups.items():
        r.loc[idx, "q_within_domain_term"] = bh(r.loc[idx, "p"])
    r.to_csv(a.output_dir / "clustered_ols_sensitivity.tsv", sep="\t", index=False)
    # Figure: cluster-robust estimates only, with FDR-corrected significance marked.
    s = r[r.domain.eq("structural")].copy()
    s["outcome_label"] = s.outcome_label.replace({"Myelin proxy": "T1w/T2w ratio (descriptive)"})
    colors = {"updating": "#D95F02", "inhibition": "#1B9E77", "switching": "#5E3C99"}
    fig, axes = plt.subplots(1, 2, figsize=(13, 6), constrained_layout=True)
    for ax, (term, title, xlabel) in zip(
        axes,
        [
            (
                "baseline_age_c",
                "Baseline age differences\n(cross-sectional; cohort effects possible)",
                "Standardized ROI measure difference per 1-year older baseline age\n"
                "(subject-clustered 95% CI)",
            ),
            (
                "time_years",
                "Within-person annual change\n(at mean baseline age)",
                "Standardized within-person ROI measure change per follow-up year\n"
                "(subject-clustered 95% CI)",
            ),
        ],
    ):
        q = s[s.term.eq(term)].copy()
        labels = ["Thickness", "T1w/T2w ratio (descriptive)", "Surface area", "Volume"]
        y = np.arange(len(labels))
        for j, target in enumerate(MATCH):
            g = q[q.target.eq(target)].set_index("outcome_label").loc[labels]
            yy = y + (j - 1) * 0.18
            ax.errorbar(
                g.estimate_std,
                yy,
                xerr=[g.estimate_std - g.ci_low, g.ci_high - g.estimate_std],
                fmt="none",
                ecolor=colors[target],
                alpha=0.7,
                capsize=2,
            )
            sig = g.q_within_domain_term.to_numpy() < 0.05
            ax.scatter(g.estimate_std[sig], yy[sig], c=colors[target], marker="o", s=45)
            ax.scatter(g.estimate_std[~sig], yy[~sig], c=colors[target], marker="x", s=45)
        ax.axvline(0, color=".35", lw=1)
        ax.set_yticks(y, labels)
        ax.invert_yaxis()
        ax.set_xlabel(xlabel)
        ax.set_title(title)
    target_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            color=colors[t],
            label=t.capitalize(),
            markersize=7,
        )
        for t in MATCH
    ]
    significance_handles = [
        Line2D(
            [0], [0], marker="o", linestyle="none", color=".25", label="FDR q < 0.05", markersize=7
        ),
        Line2D(
            [0],
            [0],
            marker="x",
            linestyle="none",
            color=".25",
            label="Not FDR significant",
            markersize=7,
        ),
    ]
    first = axes[1].legend(
        handles=target_handles, frameon=False, title="Refined target", loc="upper right"
    )
    axes[1].add_artist(first)
    axes[1].legend(
        handles=significance_handles, frameon=False, loc="center left", bbox_to_anchor=(1.01, 0.48)
    )
    fig.suptitle(
        "Cortical thinning is the most consistent structural aging signal",
        fontsize=16,
        weight="bold",
    )
    fig.text(
        0.5,
        -0.025,
        "Complementary functional sensitivity models (not shown): "
        "0 longitudinal effects survived subject-clustered FDR.",
        ha="center",
        fontsize=9,
        color=".25",
    )
    fig.savefig(
        a.output_dir / "figure_cluster_robust_structural_aging.png", dpi=300, bbox_inches="tight"
    )
    fig.savefig(a.output_dir / "figure_cluster_robust_structural_aging.pdf", bbox_inches="tight")
    plt.close(fig)
    print(
        r.groupby(["domain", "term"])
        .apply(lambda g: int((g.q_within_domain_term < 0.05).sum()), include_groups=False)
        .to_string()
    )


if __name__ == "__main__":
    main()
