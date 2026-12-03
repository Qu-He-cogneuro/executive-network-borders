#!/usr/bin/env python3
"""Longitudinal mixed models and compact pilot figures for AABC target metrics."""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

NETWORK_COLUMN = {
    "updating": "Default",
    "inhibition": "Cingulo-Opercular",
    "switching": "Dorsal-attention",
}
OUTCOMES = {
    "CBF": "cbf_pvcorr",
    "ATT": "att_pvcorr",
    "CARIT amplitude": "carit_amplitude",
    "CARIT matching covariance": "carit_matching",
    "CARIT network specificity": "carit_cv_specificity",
    "Rest matching covariance": "rest_matching",
    "Rest network specificity": "rest_cv_specificity",
}


def args():
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    return p.parse_args()


def numeric_age(series: pd.Series) -> pd.Series:
    return pd.to_numeric(
        series.astype(str).str.extract(r"(\d+(?:\.\d+)?)", expand=False),
        errors="coerce",
    )


def fit_one(data: pd.DataFrame, target: str, label: str, outcome: str) -> dict:
    d = data.loc[data["target"].eq(target)].copy()
    d["y_raw"] = pd.to_numeric(d[outcome], errors="coerce")
    d = d.dropna(subset=["y_raw", "time_years", "baseline_age", "sex", "study"])
    d["y"] = (d["y_raw"] - d["y_raw"].mean()) / d["y_raw"].std(ddof=1)
    d["baseline_age_c"] = d["baseline_age"] - data["baseline_age"].mean()
    formula = "y ~ time_years * baseline_age_c + C(sex) + C(study)"
    result, method, warning_text = None, "MixedLM random intercept", ""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            result = smf.mixedlm(formula, d, groups=d["subject"]).fit(
                reml=False, method="lbfgs", maxiter=500, disp=False
            )
            if not result.converged:
                raise RuntimeError("MixedLM did not converge")
        except Exception as exc:
            method = "OLS with subject-clustered SE (fallback)"
            warning_text = repr(exc)
            result = smf.ols(formula, d).fit(cov_type="cluster", cov_kwds={"groups": d["subject"]})
        if caught:
            warning_text = "; ".join([warning_text] + [str(w.message) for w in caught])
    terms = ["time_years", "baseline_age_c", "time_years:baseline_age_c"]
    rows = []
    ci = result.conf_int()
    for term in terms:
        rows.append(
            {
                "target": target,
                "outcome_label": label,
                "outcome": outcome,
                "term": term,
                "estimate_std": float(result.params[term]),
                "se": float(result.bse[term]),
                "ci_low": float(ci.loc[term, 0]),
                "ci_high": float(ci.loc[term, 1]),
                "p": float(result.pvalues[term]),
                "n_observations": int(result.nobs),
                "n_subjects": int(d.subject.nunique()),
                "method": method,
                "warning": warning_text.strip("; "),
            }
        )
    return {"rows": rows, "data": d}


def main():
    a = args()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(a.input, sep="\t")
    d["age_numeric"] = numeric_age(d["age_open"])
    baseline = (
        d.loc[d["visit"].eq("V1"), ["subject", "age_numeric"]]
        .drop_duplicates("subject")
        .rename(columns={"age_numeric": "baseline_age"})
    )
    d = d.merge(baseline, on="subject", how="left", validate="many_to_one")
    for target, network in NETWORK_COLUMN.items():
        hit = d["target"].eq(target)
        d.loc[hit, "carit_matching"] = d.loc[hit, f"carit_cv_to_{network}"]
        d.loc[hit, "rest_matching"] = d.loc[hit, f"rest_cv_to_{network}"]
    d.to_csv(a.output_dir / "model_input.tsv", sep="\t", index=False)

    model_rows = []
    plot_data = {}
    for target in NETWORK_COLUMN:
        for label, outcome in OUTCOMES.items():
            fit = fit_one(d, target, label, outcome)
            model_rows.extend(fit["rows"])
            plot_data[(target, label)] = fit["data"]
    models = pd.DataFrame(model_rows)
    models["q_within_term"] = np.nan
    for term, ix in models.groupby("term").groups.items():
        models.loc[ix, "q_within_term"] = multipletests(models.loc[ix, "p"], method="fdr_bh")[1]
    models.to_csv(a.output_dir / "longitudinal_models.tsv", sep="\t", index=False)

    primary = models.loc[models.target.eq("inhibition") & models.term.eq("time_years")].sort_values(
        "estimate_std"
    )
    fig, ax = plt.subplots(figsize=(8.2, 4.5))
    y = np.arange(len(primary))
    ax.errorbar(
        primary["estimate_std"],
        y,
        xerr=[
            primary["estimate_std"] - primary["ci_low"],
            primary["ci_high"] - primary["estimate_std"],
        ],
        fmt="o",
        color="#722657",
        ecolor="#9f7790",
        capsize=3,
    )
    ax.axvline(0, color="0.35", lw=1)
    ax.set_yticks(y, primary["outcome_label"])
    ax.set_xlabel("Standardized change per year (95% CI)")
    ax.set_title("Inhibition-defined target: longitudinal pilot estimates")
    fig.tight_layout()
    fig.savefig(a.output_dir / "inhibition_longitudinal_forest.png", dpi=240)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    colors = {"updating": "#c03d3e", "inhibition": "#3a7d44", "switching": "#3567a8"}
    for ax, target in zip(axes, NETWORK_COLUMN):
        x = plot_data[(target, "CBF")]
        for _, subject in x.groupby("subject"):
            ax.plot(subject.time_years, subject.y_raw, color=colors[target], alpha=0.18, lw=0.8)
        means = (
            x.groupby("visit", as_index=False)
            .agg(time_years=("time_years", "mean"), mean=("y_raw", "mean"), se=("y_raw", "sem"))
            .sort_values("time_years")
        )
        ax.errorbar(
            means.time_years,
            means["mean"],
            yerr=means.se,
            color=colors[target],
            marker="o",
            lw=2,
            capsize=3,
        )
        ax.set_title(target.capitalize())
        ax.set_xlabel("Years from V1")
    axes[0].set_ylabel("PV-corrected target CBF")
    fig.suptitle("ASL trajectories in Assem-defined executive-function targets")
    fig.tight_layout()
    fig.savefig(a.output_dir / "target_cbf_trajectories.png", dpi=240)
    plt.close(fig)

    summary = {
        "subjects": int(d.subject.nunique()),
        "sessions": int(d.id_event.nunique()),
        "visit_counts": d.drop_duplicates("id_event").visit.value_counts().sort_index().to_dict(),
        "age_range_at_v1": [float(d.baseline_age.min()), float(d.baseline_age.max())],
        "model": "random-intercept mixed model; fallback to subject-clustered OLS if singular",
        "formula": "z(outcome) ~ time * baseline_age + sex + study",
        "multiplicity": "Benjamini-Hochberg across 21 target/outcome tests separately per term",
        "primary_scope": "inhibition target; updating and switching exploratory",
    }
    (a.output_dir / "model_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
