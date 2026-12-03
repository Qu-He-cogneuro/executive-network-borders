#!/usr/bin/env python3
"""Full-cohort longitudinal validation models for refined AABC targets."""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

MATCH = {
    "updating": "Default",
    "inhibition": "Cingulo-Opercular",
    "switching": "Dorsal-attention",
}
OUTCOMES = {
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


def args():
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    return p.parse_args()


def main():
    a = args()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(a.input, sep="\t", low_memory=False)
    d["age_numeric"] = pd.to_numeric(
        d["age_open"].astype(str).str.extract(r"(\d+(?:\.\d+)?)", expand=False),
        errors="coerce",
    )
    baseline = (
        d.loc[d.event.eq("V1"), ["id", "age_numeric"]]
        .drop_duplicates("id")
        .rename(columns={"age_numeric": "baseline_age"})
    )
    d = d.merge(baseline, on="id", how="left", validate="many_to_one")
    d["baseline_age_c"] = d["baseline_age"] - d["baseline_age"].mean()
    for target, network in MATCH.items():
        hit = d.target.eq(target)
        d.loc[hit, "rest_full_matching"] = d.loc[hit, f"rest_full_to_{network}"]
        d.loc[hit, "rest_partial_matching"] = d.loc[hit, f"rest_partial_to_{network}"]
        d.loc[hit, "carit_full_matching"] = d.loc[hit, f"carit_full_to_{network}"]
        d.loc[hit, "carit_partial_matching"] = d.loc[hit, f"carit_partial_to_{network}"]

    rows = []
    formula = "y ~ time_years * baseline_age_c + C(sex) + C(study) + C(site)"
    for target in MATCH:
        for label, outcome in OUTCOMES.items():
            x = d.loc[d.target.eq(target)].copy()
            x["raw"] = pd.to_numeric(x[outcome], errors="coerce")
            x = x.dropna(subset=["raw", "time_years", "baseline_age", "sex", "study", "site"])
            x["y"] = (x.raw - x.raw.mean()) / x.raw.std(ddof=1)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                fit = smf.mixedlm(formula, x, groups=x["id"]).fit(
                    reml=False, method="lbfgs", maxiter=500, disp=False
                )
            ci = fit.conf_int()
            for term in ("time_years", "baseline_age_c", "time_years:baseline_age_c"):
                rows.append(
                    {
                        "target": target,
                        "outcome_label": label,
                        "outcome": outcome,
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
    results = pd.DataFrame(rows)
    results["q_within_term"] = np.nan
    for term, ix in results.groupby("term").groups.items():
        results.loc[ix, "q_within_term"] = multipletests(results.loc[ix, "p"], method="fdr_bh")[1]
    results.to_csv(a.output_dir / "fullcohort_longitudinal_models.tsv", sep="\t", index=False)
    inhibition = results.loc[results.target.eq("inhibition")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    panels = [
        ("baseline_age_c", "Baseline-age association\n(SD per year of age)"),
        ("time_years", "Longitudinal change\n(SD per follow-up year)"),
    ]
    for ax, (term, title) in zip(axes, panels):
        panel = inhibition.loc[inhibition.term.eq(term)].sort_values("estimate_std")
        y = np.arange(len(panel))
        significant = panel.q_within_term < 0.05
        ax.errorbar(
            panel.estimate_std,
            y,
            xerr=[panel.estimate_std - panel.ci_low, panel.ci_high - panel.estimate_std],
            fmt="none",
            ecolor="#9f7790",
            capsize=3,
        )
        ax.scatter(
            panel.estimate_std,
            y,
            c=np.where(significant, "#722657", "#aaa2a8"),
            s=42,
            zorder=3,
        )
        ax.axvline(0, color="0.35", lw=1)
        ax.set_yticks(y, panel.outcome_label)
        ax.set_title(title)
        ax.set_xlabel("Standardized estimate (95% CI)")
    fig.suptitle("Refined inhibition border target · AABC full cohort")
    fig.tight_layout()
    fig.savefig(a.output_dir / "inhibition_fullcohort_forest.png", dpi=240)
    plt.close(fig)
    summary = {
        "subjects": int(d.id.nunique()),
        "sessions": int(d.id_event.nunique()),
        "formula": formula,
        "random_effect": "subject intercept",
        "primary_target": "inhibition",
        "multiple_testing": (
            f"BH-FDR across {len(MATCH) * len(OUTCOMES)} target/outcome tests "
            "separately per term"
        ),
        "all_models_converged": bool(results.converged.all()),
    }
    (a.output_dir / "fullcohort_model_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
