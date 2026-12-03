#!/usr/bin/env python3
"""Consistency checks of the result tables (sample sizes, value ranges, recomputed summaries),
plus tests derived from them. Writes check_summary.json to --output-dir."""

from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest, ttest_1samp


def bh(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    x = p[o]
    q = np.minimum.accumulate((x * len(x) / np.arange(1, len(x) + 1))[::-1])[::-1]
    z = np.empty_like(q)
    z[o] = np.minimum(q, 1)
    return z


def cli():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--output-dir", type=Path, required=True)
    return p.parse_args()


def main():
    a = cli()
    out = a.output_dir
    out.mkdir(parents=True, exist_ok=True)
    checks = []
    derived = []

    def check(name, ok, detail, severity="error"):
        checks.append(
            {"check": name, "pass": bool(ok), "severity": severity, "detail": str(detail)}
        )

    def read(rel, **kw):
        return pd.read_csv(a.root / rel, sep="\t", **kw)

    # HCP working-memory MVPA.
    wm = read("outputs/hcp30_wm_mvpa/hcp_wm_mvpa_runwise.tsv", dtype={"subject": str})
    wmt = read("outputs/hcp30_wm_mvpa/hcp_wm_mvpa_tests.tsv")
    check("HCP WM sample", wm.subject.nunique() == 30, f"{wm.subject.nunique()} subjects")
    check(
        "HCP WM direction separation",
        (wm.train_run != wm.test_run).all(),
        "train and test runs never identical",
    )
    check(
        "HCP WM AUC range",
        wm[["fixed_auc", "individualized_auc"]].apply(lambda x: x.between(0, 1).all()).all(),
        "all AUC in [0,1]",
    )
    calc = (
        wm.groupby(["subject", "target"])[["fixed_auc", "individualized_auc"]].mean().reset_index()
    )
    calc["gain"] = calc.individualized_auc - calc.fixed_auc
    for target, g in calc.groupby("target"):
        row = wmt[wmt.target.eq(target)].iloc[0]
        check(
            f"HCP WM means {target}",
            np.allclose(
                [g.fixed_auc.mean(), g.individualized_auc.mean(), g.gain.mean()],
                [row.fixed_auc, row.individualized_auc, row.mean_gain],
                atol=1e-12,
            ),
            "run-wise aggregation matches the summary table",
        )
        for metric in ("fixed_auc", "individualized_auc"):
            z = ttest_1samp(g[metric], 0.5, alternative="greater")
            derived.append(
                {
                    "family": "HCP WM chance",
                    "target": target,
                    "metric": metric,
                    "estimate": g[metric].mean(),
                    "n": len(g),
                    "p": z.pvalue,
                }
            )

    # Prospective CARIT MVPA.
    cm = read("outputs/aabc_carit_longitudinal_mvpa/carit_mvpa_runwise.tsv", dtype={"subject": str})
    cmt = read("outputs/aabc_carit_longitudinal_mvpa/carit_mvpa_tests.tsv")
    cbd = read(
        "outputs/aabc_carit_longitudinal_mvpa/carit_mvpa_behavior_data.tsv", dtype={"subject": str}
    )
    check(
        "CARIT held-out visits",
        set(cm.visit).issubset({"V2", "V3", "V4"}),
        sorted(cm.visit.unique()),
    )
    check(
        "CARIT sample",
        cm.subject.nunique() == 28,
        f"{cm.subject.nunique()} subjects, {cm[['subject','visit']].drop_duplicates().shape[0]} sessions",
    )
    check(
        "CARIT AUC range",
        cm[["fixed_auc", "individualized_auc"]].apply(lambda x: x.between(0, 1).all()).all(),
        "all AUC in [0,1]",
    )
    check(
        "CARIT observed denominator",
        (cbd.n_nogo_cr + cbd.n_nogo_fa).eq(24).all(),
        "all behavior rows use 24 observed No-Go events",
    )
    check(
        "CARIT accuracy formula",
        np.allclose(cbd.nogo_accuracy, cbd.n_nogo_cr / 24),
        "No-Go accuracy equals CR/(CR+FA)",
    )
    cc = cm.groupby(["subject", "target"])[["fixed_auc", "individualized_auc"]].mean().reset_index()
    cc["gain"] = cc.individualized_auc - cc.fixed_auc
    for target, g in cc.groupby("target"):
        row = cmt[cmt.target.eq(target)].iloc[0]
        check(
            f"CARIT means {target}",
            np.allclose(
                [g.fixed_auc.mean(), g.individualized_auc.mean(), g.gain.mean()],
                [row.fixed_auc, row.individualized_auc, row.mean_gain],
                atol=1e-12,
            ),
            "runwise aggregation matches table",
        )
        for metric in ("fixed_auc", "individualized_auc"):
            z = ttest_1samp(g[metric], 0.5, alternative="greater")
            derived.append(
                {
                    "family": "AABC CARIT chance",
                    "target": target,
                    "metric": metric,
                    "estimate": g[metric].mean(),
                    "n": len(g),
                    "p": z.pvalue,
                }
            )

    # Task GLM sample/QC and exact event accounting.
    roi = read("outputs/carrit_refined_vertex_glm/carit_refined_roi_glm.tsv")
    qc = read("outputs/carrit_poster/carit_bilateral_qc_sessions.tsv")
    counts = roi[["id_event", "n_nogo_cr", "n_nogo_fa"]].drop_duplicates()
    check(
        "CARIT event accounting",
        (counts.n_nogo_cr + counts.n_nogo_fa).eq(24).all(),
        f"{len(counts)} modeled sessions",
    )
    check(
        "CARIT GLM modeled sessions",
        roi.id_event.nunique() == 115,
        f"{roi.id_event.nunique()} sessions",
    )
    check(
        "CARIT post-QC sessions", qc.id_event.nunique() == 112, f"{qc.id_event.nunique()} sessions"
    )
    check(
        "CARIT QC thresholds",
        (qc.mean_relative_rms.le(0.30) & qc.n_go_hit.ge(40) & qc.n_nogo_cr.ge(10)).all(),
        "motion and trial-count thresholds all satisfied",
    )
    cond = (
        roi[["id_event", "design_condition_number"]]
        .drop_duplicates("id_event")
        .loc[lambda x: x.id_event.isin(qc.id_event)]
    )
    check(
        "CARIT design conditioning",
        cond.design_condition_number.lt(1000).all(),
        f"max={cond.design_condition_number.max():.2f}",
    )

    # Rest fingerprints and gradients.
    for label, prefix, nsub in [
        ("HCP", "outputs/hcp30_aabc_rest_gradients/hcp_fingerprint", 30),
        ("AABC", "outputs/aabc30_rest_gradients/fingerprint", 30),
    ]:
        ids = read(prefix + "_identification.tsv")
        correct = "correct" if "correct" in ids else "correct_subject"
        check(
            f"{label} fingerprint IDs",
            ids[correct].isin([True, False]).all(),
            f"{len(ids)} queries",
        )
        for target, g in ids.groupby("target"):
            accuracy = g[correct].mean()
            p = binomtest(int(g[correct].sum()), len(g), 1 / nsub, alternative="greater").pvalue
            derived.append(
                {
                    "family": f"{label} fingerprint identification",
                    "target": target,
                    "metric": "accuracy",
                    "estimate": accuracy,
                    "n": len(g),
                    "p": p,
                }
            )
    matched = read(
        "outputs/hcp30_aabc_rest_gradients/matched_rest_metrics.tsv", dtype={"subject": str}
    )
    check(
        "Matched rest cohorts",
        set(matched.cohort) == {"HCP-YA", "AABC-V1"},
        matched.groupby("cohort").subject.nunique().to_dict(),
    )
    numeric = matched.select_dtypes(include=np.number)
    check(
        "Matched rest finite",
        np.isfinite(numeric.to_numpy()).all(),
        f"{numeric.shape[1]} numeric columns",
    )
    cohort = read("outputs/hcp30_aabc_rest_gradients/hcp_aabc_cohort_tests.tsv")
    check(
        "Matched-rest BH",
        np.allclose(cohort.q_permutation, bh(cohort.permutation_p)),
        "18-test BH values reproduce",
    )
    ag = read("outputs/aabc30_rest_gradients/aabc30_rest_gradient_fingerprints.tsv")
    check(
        "AABC gradients finite",
        np.isfinite(ag.select_dtypes(include=np.number).to_numpy()).all(),
        f"{ag.id_event.nunique()} sessions",
    )

    # Full cohort and structure.
    fc = read("outputs/aabc_fullcohort_refined_v2/fullcohort_refined_metrics.tsv", low_memory=False)
    check(
        "Full cohort sample",
        fc.id.nunique() == 1390 and fc.id_event.nunique() == 2789,
        f"{fc.id.nunique()} subjects, {fc.id_event.nunique()} sessions",
    )
    check(
        "Full cohort unique rows",
        not fc.duplicated(["id_event", "target"]).any(),
        f"{len(fc)} subject-session-target rows",
    )
    fm = read("outputs/aabc_fullcohort_refined_models_v2/fullcohort_longitudinal_models.tsv")
    for term, g in fm.groupby("term"):
        check(f"Full-cohort BH {term}", np.allclose(g.q_within_term, bh(g.p)), f"{len(g)} tests")
    singular = fm.warnings.fillna("").str.contains("singular", case=False).sum()
    check(
        "Full-cohort random effects nonsingular",
        singular == 0,
        f"{singular}/{len(fm)} coefficient rows inherit singular-fit warning",
        "warning",
    )
    sensitivity = out / "clustered_ols_sensitivity.tsv"
    if sensitivity.exists():
        cs = pd.read_csv(sensitivity, sep="\t")
        cfunc = cs[cs.domain.eq("functional")]
        robust_time = int(
            ((cfunc.term == "time_years") & (cfunc.q_within_domain_term < 0.05)).sum()
        )
        check(
            "Functional longitudinal mixed/cluster sensitivity",
            robust_time > 0,
            f"{robust_time} functional time effects survive subject-clustered OLS FDR; "
            "report mixed-model time effects as non-robust",
            "warning",
        )
    sm = read("outputs/aabc_multimodal_behavior_structure/structural_longitudinal_models.tsv")
    for term, g in sm.groupby("term"):
        check(f"Structural BH {term}", np.allclose(g.q_within_term, bh(g.p)), f"{len(g)} tests")
    if sensitivity.exists():
        cs = pd.read_csv(sensitivity, sep="\t")
        cstruct = cs[cs.domain.eq("structural")]
        robust_time = int(
            ((cstruct.term == "time_years") & (cstruct.q_within_domain_term < 0.05)).sum()
        )
        check(
            "Structural longitudinal clustered sensitivity",
            robust_time == 4,
            f"{robust_time} structural time effects survive clustered OLS FDR",
        )
    bm = read("outputs/aabc_multimodal_behavior_structure/matched_behavior_mixed_models.tsv")
    valid = bm[bm.term.ne("MODEL_FAILURE")]
    for term, g in valid.groupby("term"):
        check(f"Behavior BH {term}", np.allclose(g.q_within_term, bh(g.p)), f"{len(g)} tests")

    # HCP task multiclass and spatial-null analysis.
    td = json.loads((a.root / "outputs/hcp30_task_decoding/run_summary.json").read_text())
    check("HCP task decoding sample", td["subjects"] == 30 and td["samples"] == 90, str(td))
    pk = read("outputs/hcp30_border_peakness/peakness_tests.tsv")
    check("Peakness q range", pk.q_parametric.between(0, 1).all(), f"{len(pk)} task-target tests")
    ind = read("outputs/hcp30_border_peakness/individualization_tests.tsv")
    check(
        "Individualization q range",
        ind.select_dtypes(include=np.number).replace([np.inf, -np.inf], np.nan).notna().all().all(),
        f"{len(ind)} tests",
    )

    derived = pd.DataFrame(derived)
    if len(derived):
        derived["q_within_family"] = np.nan
        for family, idx in derived.groupby("family").groups.items():
            derived.loc[idx, "q_within_family"] = bh(derived.loc[idx, "p"])
    pd.DataFrame(checks).to_csv(out / "sanity_checks.tsv", sep="\t", index=False)
    derived.to_csv(out / "independent_chance_tests.tsv", sep="\t", index=False)
    failed = [x for x in checks if not x["pass"] and x["severity"] == "error"]
    warnings = [x for x in checks if not x["pass"] and x["severity"] == "warning"]
    summary = {
        "checks": len(checks),
        "errors": len(failed),
        "warnings": len(warnings),
        "status": "PASS" if not failed else "FAIL",
        "failed_checks": failed,
        "warning_checks": warnings,
    }
    (out / "check_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
