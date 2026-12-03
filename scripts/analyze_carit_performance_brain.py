#!/usr/bin/env python3
"""Link exact-vertex CARIT activation to in-scanner and Flanker performance."""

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


def cli():
    p = argparse.ArgumentParser()
    p.add_argument("--roi-table", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    return p.parse_args()


def fit_with_fallback(formula, data):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            fit = smf.mixedlm(formula, data, groups=data.subject).fit(
                reml=False, method="lbfgs", maxiter=500, disp=False
            )
            warning_text = "; ".join(str(w.message) for w in caught)
            if float(np.asarray(fit.cov_re).max()) < 1e-7 or "singular" in warning_text.lower():
                raise RuntimeError("singular random intercept")
            method = "random-intercept MixedLM"
        except Exception:
            fit = smf.ols(formula, data).fit(cov_type="cluster", cov_kwds={"groups": data.subject})
            method = "OLS with subject-clustered SE"
    return fit, method, "; ".join(str(w.message) for w in caught)


def main():
    a = cli()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    roi = pd.read_csv(a.roi_table, sep="\t")
    roi["qc_pass"] = (
        (roi.mean_relative_rms <= 0.30)
        & (roi.n_go_hit >= 40)
        & (roi.n_nogo_cr >= 10)
        & (roi.design_rank == roi.design_columns)
        & (roi.design_condition_number < 1000)
    )
    roi = roi[roi.qc_pass].copy()
    roi["weighted"] = roi.psc_nogo_minus_go * roi.n_vertices
    session = roi.groupby(["subject", "visit", "id_event", "target"], as_index=False).agg(
        weighted=("weighted", "sum"),
        n_vertices=("n_vertices", "sum"),
        n_nogo_cr=("n_nogo_cr", "first"),
        n_nogo_fa=("n_nogo_fa", "first"),
        flanker=("tlbx_fica_uncorrected_standard_score", "first"),
        time_years=("time_years", "first"),
        age_open=("age_open", "first"),
        sex=("sex", "first"),
        study=("study", "first"),
        site=("site", "first"),
        mean_relative_rms=("mean_relative_rms", "first"),
    )
    session["psc"] = session.weighted / session.n_vertices
    wide = session.pivot(index="id_event", columns="target", values="psc").reset_index()
    cov = session.drop_duplicates("id_event").drop(
        columns=["target", "weighted", "n_vertices", "psc"]
    )
    wide = wide.merge(cov, on="id_event", validate="one_to_one")
    wide["inhibition_specificity"] = wide.inhibition - (wide.updating + wide.switching) / 2
    wide["nogo_accuracy"] = wide.n_nogo_cr / (wide.n_nogo_cr + wide.n_nogo_fa)
    wide["nogo_empirical_logit"] = np.log((wide.n_nogo_cr + 0.5) / (wide.n_nogo_fa + 0.5))
    wide["baseline_age"] = pd.to_numeric(
        wide.age_open.astype(str).str.extract(r"(\d+(?:\.\d+)?)", expand=False),
        errors="coerce",
    )
    age = wide[wide.visit.eq("V1")][["subject", "baseline_age"]].drop_duplicates("subject")
    age = age.rename(columns={"baseline_age": "age_v1"})
    wide = wide.drop(columns="baseline_age").merge(age, on="subject", how="left")
    wide["age_v1_c"] = wide.age_v1 - wide.age_v1.mean()
    wide["flanker_z"] = (wide.flanker - wide.flanker.mean()) / wide.flanker.std(ddof=1)

    rows = []
    formulas = {}
    for predictor in ["inhibition", "inhibition_specificity"]:
        x = wide.dropna(
            subset=[
                predictor,
                "nogo_empirical_logit",
                "flanker_z",
                "time_years",
                "age_v1_c",
                "sex",
                "study",
                "site",
                "mean_relative_rms",
            ]
        ).copy()
        x["brain_z"] = (x[predictor] - x[predictor].mean()) / x[predictor].std(ddof=1)
        x["brain_between"] = x.groupby("subject").brain_z.transform("mean")
        x["brain_within"] = x.brain_z - x.brain_between
        for outcome, outcome_label in [
            ("nogo_empirical_logit", "CARIT NoGo performance"),
            ("flanker_z", "NIH Flanker"),
        ]:
            formula = (
                f"{outcome} ~ brain_between + brain_within + time_years + age_v1_c "
                "+ mean_relative_rms + C(sex) + C(study) + C(site)"
            )
            fit, method, caught = fit_with_fallback(formula, x)
            formulas[f"{predictor}:{outcome}"] = formula
            ci = fit.conf_int()
            for term in ["brain_between", "brain_within"]:
                rows.append(
                    {
                        "predictor": predictor,
                        "outcome": outcome_label,
                        "term": term,
                        "estimate": fit.params[term],
                        "se": fit.bse[term],
                        "ci_low": ci.loc[term, 0],
                        "ci_high": ci.loc[term, 1],
                        "p": fit.pvalues[term],
                        "n_observations": len(x),
                        "n_subjects": x.subject.nunique(),
                        "method": method,
                        "warnings": caught,
                    }
                )
    result = pd.DataFrame(rows)
    result["q_fdr"] = multipletests(result.p, method="fdr_bh")[1]
    result.to_csv(a.output_dir / "carit_performance_models.tsv", sep="\t", index=False)
    wide.to_csv(a.output_dir / "carit_performance_sessions.tsv", sep="\t", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), constrained_layout=True)
    subject = wide.groupby("subject", as_index=False).agg(
        inhibition_specificity=("inhibition_specificity", "mean"),
        nogo_accuracy=("nogo_accuracy", "mean"),
        flanker=("flanker", "mean"),
    )
    for ax, outcome, ylabel, letter in [
        (axes[0], "nogo_accuracy", "CARIT NoGo accuracy", "A"),
        (axes[1], "flanker", "NIH Flanker standard score", "B"),
    ]:
        ax.scatter(
            subject.inhibition_specificity, subject[outcome], s=46, color="#762A83", alpha=0.78
        )
        slope, intercept = np.polyfit(subject.inhibition_specificity, subject[outcome], 1)
        xx = np.linspace(
            subject.inhibition_specificity.min(), subject.inhibition_specificity.max(), 100
        )
        ax.plot(xx, intercept + slope * xx, color="#333333")
        r = np.corrcoef(subject.inhibition_specificity, subject[outcome])[0, 1]
        ax.set(
            xlabel="Mean inhibition specificity (% signal)",
            ylabel=ylabel,
            title=f"{letter}  Subject means · r={r:.2f}",
        )
    fig.suptitle(
        "Exact-vertex CARIT recruitment and inhibitory performance", fontsize=15, weight="bold"
    )
    fig.savefig(a.output_dir / "poster_carit_brain_performance.png", dpi=300, bbox_inches="tight")
    fig.savefig(a.output_dir / "poster_carit_brain_performance.pdf", bbox_inches="tight")
    summary = {
        "sessions": int(wide.id_event.nunique()),
        "subjects": int(wide.subject.nunique()),
        "models": formulas,
        "note": (
            "NoGo accuracy is derived from EV counts. Empirical logits use a 0.5 "
            "continuity correction. Associations are observational."
        ),
    }
    (a.output_dir / "carit_performance_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
