#!/usr/bin/env python3
"""Independent HCP-YA validation of Assem-derived executive border targets.

Reads HCP-YA 2025 Task3TRecommended ZIP files without extracting them. Fits
transparent run-wise OLS GLMs for the three cognitive-demand contrasts used by
Assem et al. (2020): WM 2-back>0-back, relational>match, and math>story.

The HCP-YA 3T acquisition TR is explicitly fixed at 0.72 s because some
repackaged CIFTI series axes expose a generic 1.0-s step.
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
from scipy.stats import pearsonr, ttest_1samp, ttest_rel
from statsmodels.stats.multitest import multipletests

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_carit_refined_vertex_glm import dct_highpass, event_regressor, mask_indices, read_events

TASKS = {
    "WM": {
        "conditions": [
            "0bk_body",
            "0bk_faces",
            "0bk_places",
            "0bk_tools",
            "2bk_body",
            "2bk_faces",
            "2bk_places",
            "2bk_tools",
        ],
        "weights": {
            "0bk_body": -0.25,
            "0bk_faces": -0.25,
            "0bk_places": -0.25,
            "0bk_tools": -0.25,
            "2bk_body": 0.25,
            "2bk_faces": 0.25,
            "2bk_places": 0.25,
            "2bk_tools": 0.25,
        },
        "contrast": "2-back > 0-back",
        "stats_file": "WM_Stats.csv",
    },
    "RELATIONAL": {
        "conditions": ["match", "relation", "error"],
        "weights": {"match": -1.0, "relation": 1.0},
        "contrast": "relational > match",
        "stats_file": "RELATIONAL_Stats.csv",
    },
    "LANGUAGE": {
        "conditions": ["story", "math"],
        "weights": {"story": -1.0, "math": 1.0},
        "contrast": "math > story",
        "stats_file": "LANGUAGE_Stats.csv",
    },
}
COLORS = {"updating": "#D95F02", "inhibition": "#1B9E77", "switching": "#5E3C99"}


def cli():
    p = argparse.ArgumentParser()
    p.add_argument("--hcp-dir", type=Path, required=True)
    p.add_argument("--mask-dir", type=Path, required=True)
    p.add_argument("--core-md", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--tr", type=float, default=0.72)
    p.add_argument("--highpass-seconds", type=float, default=200.0)
    p.add_argument("--limit", type=int)
    return p.parse_args()


def subject_id(path):
    return re.match(r"(\d+)_", path.name).group(1)


def target_indices(mask_dir):
    masks, _ = mask_indices(mask_dir)
    bilateral = {}
    hemispheric = {}
    for target, hemis in masks.items():
        bilateral[target] = np.unique(np.concatenate([x["dense_index"] for x in hemis.values()]))
        for hemi, x in hemis.items():
            hemispheric[f"{target}_{hemi}"] = np.asarray(x["dense_index"], int)
    return bilateral, hemispheric


def core_md_indices(path):
    img = nib.load(path)
    values = np.asarray(img.dataobj)[0]
    return np.flatnonzero(values > 0).astype(int)


def build_design(events, movement, ntime, tr, cutoff, weights):
    columns, names = [], []
    for condition, ev in events.items():
        canonical = event_regressor(ev, ntime, tr)
        derivative = np.gradient(canonical, tr)
        denom = canonical @ canonical
        if denom:
            derivative -= canonical * (canonical @ derivative / denom)
        columns.extend([canonical, derivative])
        names.extend([condition, condition + "_derivative"])
    motion = np.asarray(movement, float)
    motion -= np.nanmean(motion, axis=0)
    sd = np.nanstd(motion, axis=0)
    motion = motion[:, sd > 1e-10] / sd[sd > 1e-10]
    columns.extend(motion.T)
    names.extend([f"motion_{i:02d}" for i in range(motion.shape[1])])
    hp = dct_highpass(ntime, tr, cutoff)
    columns.extend(hp.T)
    names.extend([f"highpass_{i+1}" for i in range(hp.shape[1])])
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
    x = np.column_stack(kept)
    contrast = np.zeros(x.shape[1])
    for condition, weight in weights.items():
        if condition in kept_names:
            contrast[kept_names.index(condition)] = weight
    return x, contrast, kept_names


def parse_behavior(raw, task):
    try:
        frame = pd.read_csv(io.BytesIO(raw))
    except Exception:
        return {}
    frame["ConditionName"] = frame.ConditionName.astype(str).str.upper()
    frame["Measure"] = frame.Measure.astype(str).str.upper()
    out = {}
    if task == "WM":
        for prefix in ("0BK", "2BK"):
            q = frame[(frame.Measure == "ACC") & frame.ConditionName.str.startswith(prefix)]
            out[f"{prefix.lower()}_accuracy"] = float(q.Value.mean()) if len(q) else np.nan
            q = frame[(frame.Measure == "MEDIAN_RT") & frame.ConditionName.str.startswith(prefix)]
            out[f"{prefix.lower()}_median_rt"] = float(q.Value.mean()) if len(q) else np.nan
        out["performance"] = out.get("2bk_accuracy", np.nan)
    elif task == "RELATIONAL":
        for condition in ("REL", "MATCH"):
            for measure in ("ACC", "MEDIAN_RT"):
                q = frame[(frame.ConditionName == condition) & (frame.Measure == measure)]
                out[f"{condition.lower()}_{measure.lower()}"] = (
                    float(q.Value.iloc[0]) if len(q) else np.nan
                )
        out["performance"] = out.get("rel_acc", np.nan)
    elif task == "LANGUAGE":
        for condition in ("MATH", "STORY"):
            for measure in ("ACC", "MEDIAN_RT"):
                q = frame[(frame.ConditionName == condition) & (frame.Measure == measure)]
                out[f"{condition.lower()}_{measure.lower()}"] = (
                    float(q.Value.iloc[0]) if len(q) else np.nan
                )
        out["performance"] = out.get("math_acc", np.nan)
    return out


def fit_archives(archives, bilateral, hemispheric, core_md, tr, cutoff):
    all_indices = np.unique(np.concatenate(list(bilateral.values()) + [core_md]))
    lookup = {int(v): i for i, v in enumerate(all_indices)}
    roi_sets = {**bilateral, **hemispheric, "core_MD": core_md}
    rows, vertex_rows, behavior_rows, failures = [], [], [], []
    for archive in archives:
        subject = subject_id(archive)
        try:
            with zipfile.ZipFile(archive) as zf:
                names = zf.namelist()
                for task, spec in TASKS.items():
                    for run in ("LR", "RL"):
                        suffix = (
                            f"tfMRI_{task}_{run}/"
                            f"tfMRI_{task}_{run}_Atlas_MSMAll_hp0_clean_rclean_tclean.dtseries.nii"
                        )
                        dtname = next(n for n in names if n.endswith(suffix))
                        base = dtname.rsplit("/", 1)[0]
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            img = nib.Cifti2Image.from_bytes(zf.read(dtname))
                        y = np.asarray(img.dataobj, dtype=np.float32)[:, all_indices].astype(float)
                        events = {}
                        for condition in spec["conditions"]:
                            evname = f"{base}/EVs/{condition}.txt"
                            events[condition] = (
                                read_events(zf.read(evname))
                                if evname in names
                                else np.empty((0, 3))
                            )
                        movement = np.loadtxt(
                            io.StringIO(zf.read(f"{base}/Movement_Regressors.txt").decode())
                        )
                        x, contrast, design_names = build_design(
                            events, movement, y.shape[0], tr, cutoff, spec["weights"]
                        )
                        beta = np.linalg.pinv(x) @ y
                        cope = contrast @ beta
                        psc = cope / 100.0
                        mean_scaled_psc = 100.0 * cope / np.maximum(np.mean(y, axis=0), 1e-6)
                        rms = float(
                            np.loadtxt(
                                io.StringIO(
                                    zf.read(f"{base}/Movement_RelativeRMS_mean.txt").decode()
                                )
                            )
                        )
                        for roi, dense in roi_sets.items():
                            pos = np.array([lookup[int(v)] for v in dense if int(v) in lookup])
                            rows.append(
                                {
                                    "subject": subject,
                                    "task": task,
                                    "contrast": spec["contrast"],
                                    "run": run,
                                    "roi": roi,
                                    "psc_hcp_scaling": float(np.mean(psc[pos])),
                                    "psc_vertex_mean_scaling": float(np.mean(mean_scaled_psc[pos])),
                                    "n_vertices": len(pos),
                                    "mean_relative_rms": rms,
                                    "design_rank": int(np.linalg.matrix_rank(x)),
                                    "design_columns": x.shape[1],
                                    "tr_seconds": tr,
                                    "cifti_header_step": float(img.header.get_axis(0).step),
                                }
                            )
                        for dense, value, alt in zip(all_indices, psc, mean_scaled_psc):
                            vertex_rows.append(
                                {
                                    "subject": subject,
                                    "task": task,
                                    "run": run,
                                    "dense_index": int(dense),
                                    "psc_hcp_scaling": float(value),
                                    "psc_vertex_mean_scaling": float(alt),
                                }
                            )
                        stats_name = f"{base}/EVs/{spec['stats_file']}"
                        beh = parse_behavior(zf.read(stats_name), task)
                        behavior_rows.append(
                            {
                                "subject": subject,
                                "task": task,
                                "run": run,
                                "mean_relative_rms": rms,
                                **beh,
                            }
                        )
                        del img, y, beta
        except Exception as exc:
            failures.append({"archive": str(archive), "error": repr(exc)})
        print(f"Completed {subject}", flush=True)
    return (pd.DataFrame(rows), pd.DataFrame(vertex_rows), pd.DataFrame(behavior_rows), failures)


def group_tests(roi):
    b = (
        roi[roi.roi.isin(COLORS)]
        .groupby(["subject", "task", "roi"], as_index=False)
        .psc_hcp_scaling.mean()
    )
    tests = []
    for (task, target), g in b.groupby(["task", "roi"]):
        z = ttest_1samp(g.psc_hcp_scaling, 0)
        tests.append(
            {
                "family": "activation_vs_zero",
                "task": task,
                "target": target,
                "comparison": f"{target} > 0",
                "n": len(g),
                "estimate": g.psc_hcp_scaling.mean(),
                "t": z.statistic,
                "p": z.pvalue,
            }
        )
    for task, g in b.groupby("task"):
        w = g.pivot(index="subject", columns="roi", values="psc_hcp_scaling")
        for target in COLORS:
            other = [x for x in COLORS if x != target]
            d = w[target] - w[other].mean(axis=1)
            z = ttest_1samp(d, 0)
            tests.append(
                {
                    "family": "target_specificity",
                    "task": task,
                    "target": target,
                    "comparison": f"{target} - mean(other targets)",
                    "n": len(d),
                    "estimate": d.mean(),
                    "t": z.statistic,
                    "p": z.pvalue,
                }
            )
    out = pd.DataFrame(tests)
    out["q"] = np.nan
    for family, idx in out.groupby("family").groups.items():
        out.loc[idx, "q"] = multipletests(out.loc[idx, "p"], method="fdr_bh")[1]
    return out


def behavior_models(roi, behavior):
    # Participants, not phase-encoding runs, are the independent units.
    target = (
        roi[roi.roi.isin(COLORS)]
        .groupby(["subject", "task", "roi"], as_index=False)
        .psc_hcp_scaling.mean()
    )
    wide = target.pivot(
        index=["subject", "task"], columns="roi", values="psc_hcp_scaling"
    ).reset_index()
    beh = behavior.groupby(["subject", "task"], as_index=False).agg(
        performance=("performance", "mean"),
        mean_relative_rms=("mean_relative_rms", "mean"),
    )
    dat = beh.merge(wide, on=["subject", "task"], how="inner")
    rows = []
    for task, g in dat.groupby("task"):
        for target_name in COLORS:
            q = g[["performance", target_name, "mean_relative_rms"]].dropna().copy()
            if len(q) < 10 or q.performance.nunique() < 3:
                continue
            x = np.column_stack([np.ones(len(q)), q.mean_relative_rms.to_numpy(float)])
            brain = q[target_name].to_numpy(float)
            perf = q.performance.to_numpy(float)
            brain_resid = brain - x @ (np.linalg.pinv(x) @ brain)
            perf_resid = perf - x @ (np.linalg.pinv(x) @ perf)
            r, p = pearsonr(brain_resid, perf_resid)
            rows.append(
                {
                    "task": task,
                    "target": target_name,
                    "n_subjects": len(q),
                    "partial_r_motion": r,
                    "p": p,
                }
            )
    out = pd.DataFrame(rows)
    if len(out):
        out["q"] = multipletests(out.p, method="fdr_bh")[1]
    return dat, out


def make_figure(roi, tests, behavior_data, behavior_tests, output):
    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(14, 11), constrained_layout=True)
    b = (
        roi[roi.roi.isin(COLORS)]
        .groupby(["subject", "task", "roi"], as_index=False)
        .psc_hcp_scaling.mean()
    )
    order = ["WM", "RELATIONAL", "LANGUAGE"]
    means = b.groupby(["roi", "task"]).psc_hcp_scaling.mean().unstack().loc[list(COLORS), order]
    ax = axes[0, 0]
    vmax = max(abs(means.to_numpy()).max(), 0.01)
    image = ax.imshow(means, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    for i in range(means.shape[0]):
        for j in range(means.shape[1]):
            ax.text(
                j,
                i,
                f"{means.iloc[i, j]:.3f}",
                ha="center",
                va="center",
                color="white" if abs(means.iloc[i, j]) > 0.6 * vmax else "black",
            )
    fig.colorbar(image, ax=ax, label="% signal change", shrink=0.8)
    ax.set(xlabel="", ylabel="", title="A  Cross-task activation fingerprints")
    ax.set_yticks(range(3), [x.capitalize() for x in means.index])
    ax.set_xticks(range(3))
    ax.set_xticklabels(["2-back > 0-back", "relational > match", "math > story"], rotation=20)

    ax = axes[0, 1]
    offsets = [-0.22, 0, 0.22]
    for offset, target in zip(offsets, COLORS):
        means_t, cis_t = [], []
        for task in order:
            values = b[(b.roi == target) & (b.task == task)].psc_hcp_scaling
            means_t.append(values.mean())
            cis_t.append(1.96 * values.std(ddof=1) / np.sqrt(len(values)))
        ax.errorbar(
            np.arange(3) + offset,
            means_t,
            yerr=cis_t,
            fmt="o",
            color=COLORS[target],
            capsize=3,
            label=target.capitalize(),
        )
    ax.axhline(0, color=".3", lw=1)
    ax.set_xticks(range(3))
    ax.set(xlabel="", ylabel="% signal change", title="B  Participant-level estimates (95% CI)")
    ax.set_xticklabels(["WM", "Relational", "Language"])
    ax.legend(title="Refined target", frameon=False)

    ax = axes[1, 0]
    core = roi[roi.roi == "core_MD"].copy()
    for offset, run, color in [(-0.1, "LR", "#2166AC"), (0.1, "RL", "#B2182B")]:
        means_r, cis_r = [], []
        for task in order:
            values = core[(core.run == run) & (core.task == task)].psc_hcp_scaling
            means_r.append(values.mean())
            cis_r.append(1.96 * values.std(ddof=1) / np.sqrt(len(values)))
        ax.errorbar(
            np.arange(3) + offset, means_r, yerr=cis_r, fmt="o-", color=color, capsize=3, label=run
        )
    ax.axhline(0, color=".3", lw=1)
    ax.set_xticks(range(3))
    ax.set(xlabel="", ylabel="% signal change", title="C  Positive-control core MD response")
    ax.set_xticklabels(["WM", "Relational", "Language"])
    ax.legend(title="Phase encoding", frameon=False)

    ax = axes[1, 1]
    if len(behavior_tests):
        best = behavior_tests.sort_values("p").iloc[0]
        q = behavior_data[behavior_data.task == best.task].copy()
        x, y = q[best.target].to_numpy(), q.performance.to_numpy()
        ax.scatter(x, y, s=55, alpha=0.8, color=COLORS[best.target])
        if len(q) >= 2:
            slope, intercept = np.polyfit(x, y, 1)
            grid = np.linspace(x.min(), x.max(), 100)
            ax.plot(grid, intercept + slope * grid, color="black")
        ax.set(
            xlabel=f"{best.target.capitalize()} response (% signal)",
            ylabel="Task accuracy",
            title=(
                f"D  Best exploratory brain–behavior association\n"
                f"{best.task}: motion-adjusted r={best.partial_r_motion:.2f}, "
                f"FDR q={best.q:.3f}"
            ),
        )
    else:
        ax.axis("off")
        ax.text(0.5, 0.5, "Behavioral association unavailable", ha="center", va="center")
    fig.suptitle(
        "HCP-YA 2025 independent validation of refined executive border targets (n=30)",
        weight="bold",
        fontsize=18,
    )
    fig.savefig(output, dpi=300, bbox_inches="tight")
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def make_poster_figure(roi, output):
    """Portrait two-panel rendering for a narrow poster column."""
    plt.rcParams.update(
        {
            "font.size": 18,
            "axes.titlesize": 20,
            "axes.labelsize": 18,
            "xtick.labelsize": 16,
            "ytick.labelsize": 16,
            "legend.fontsize": 15,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(
        2,
        1,
        figsize=(10, 13.5),
        constrained_layout=True,
        gridspec_kw={"height_ratios": [1.03, 1]},
    )
    b = (
        roi[roi.roi.isin(COLORS)]
        .groupby(["subject", "task", "roi"], as_index=False)
        .psc_hcp_scaling.mean()
    )
    order = ["WM", "RELATIONAL", "LANGUAGE"]
    means = b.groupby(["roi", "task"]).psc_hcp_scaling.mean().unstack().loc[list(COLORS), order]

    ax = axes[0]
    vmax = max(abs(means.to_numpy()).max(), 0.01)
    image = ax.imshow(means, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    for i in range(means.shape[0]):
        for j in range(means.shape[1]):
            ax.text(
                j,
                i,
                f"{means.iloc[i, j]:.3f}",
                ha="center",
                va="center",
                fontsize=17,
                color="white" if abs(means.iloc[i, j]) > 0.6 * vmax else "black",
            )
    colorbar = fig.colorbar(
        image,
        ax=ax,
        label="Contrast-evoked BOLD response\n(% of mean signal)",
        shrink=0.84,
    )
    colorbar.ax.tick_params(labelsize=14)
    colorbar.set_label("Contrast-evoked BOLD response\n(% of mean signal)", fontsize=17)
    ax.set_title("A  Mean target BOLD responses across task contrasts", loc="left", pad=12)
    ax.set_yticks(range(3), [x.capitalize() for x in means.index])
    ax.set_xticks(range(3))
    ax.set_xticklabels(
        ["2-back > 0-back", "relational > match", "math > story"],
        rotation=15,
        ha="right",
    )

    ax = axes[1]
    offsets = [-0.18, 0, 0.18]
    for offset, target in zip(offsets, COLORS):
        means_t, cis_t = [], []
        for task in order:
            values = b[(b.roi == target) & (b.task == task)].psc_hcp_scaling
            means_t.append(values.mean())
            cis_t.append(1.96 * values.std(ddof=1) / np.sqrt(len(values)))
        ax.errorbar(
            np.arange(3) + offset,
            means_t,
            yerr=cis_t,
            fmt="o",
            markersize=9,
            linewidth=2.1,
            color=COLORS[target],
            capsize=5,
            label=target.capitalize(),
        )
    ax.axhline(0, color=".3", lw=1.4)
    ax.set_xticks(range(3))
    ax.set_xticklabels(["WM", "Relational", "Language"])
    ax.set_ylabel("Mean contrast-evoked BOLD response\n(% of mean signal)")
    ax.set_title(
        "B  Group-mean target BOLD contrast estimates (95% CI)",
        loc="left",
        pad=12,
    )
    ax.legend(title="Refined target", frameon=False, loc="upper left")

    fig.suptitle(
        "HCP-YA 2025 independent validation of\n" "refined executive border targets (n=30)",
        weight="bold",
        fontsize=22,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300, bbox_inches="tight")
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def main():
    a = cli()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    archives = sorted(a.hcp_dir.glob("*_Task3TRecommended.zip"))
    if a.limit:
        archives = archives[: a.limit]
    bilateral, hemispheric = target_indices(a.mask_dir)
    core_md = core_md_indices(a.core_md)
    roi, vertex, behavior, failures = fit_archives(
        archives, bilateral, hemispheric, core_md, a.tr, a.highpass_seconds
    )
    roi.to_csv(a.output_dir / "hcp_multitask_roi.tsv", sep="\t", index=False)
    vertex.to_csv(
        a.output_dir / "hcp_multitask_vertex.tsv.gz", sep="\t", index=False, compression="gzip"
    )
    behavior.to_csv(a.output_dir / "hcp_multitask_behavior.tsv", sep="\t", index=False)
    tests = group_tests(roi)
    tests.to_csv(a.output_dir / "hcp_multitask_group_tests.tsv", sep="\t", index=False)
    behavior_data, behavior_tests = behavior_models(roi, behavior)
    behavior_data.to_csv(
        a.output_dir / "hcp_multitask_behavior_model_data.tsv", sep="\t", index=False
    )
    behavior_tests.to_csv(a.output_dir / "hcp_multitask_behavior_tests.tsv", sep="\t", index=False)
    make_figure(
        roi,
        tests,
        behavior_data,
        behavior_tests,
        a.output_dir / "figure_hcp_multitask_validation.png",
    )
    make_poster_figure(
        roi,
        a.output_dir / "figure_hcp_multitask_validation_poster_column.png",
    )
    summary = {
        "subjects": int(roi.subject.nunique()) if len(roi) else 0,
        "runs": int(len(roi[["subject", "task", "run"]].drop_duplicates())),
        "failures": failures,
        "task_tr_seconds": a.tr,
        "cifti_header_steps_observed": sorted(roi.cifti_header_step.unique().tolist()),
        "primary_scaling": "HCP convention: cope/100 for time series scaled near 10,000",
        "sensitivity_scaling": "100*cope/vertex temporal mean",
        "inference": (
            "Run-wise OLS point estimates; group inference uses subjects as the "
            "independent unit. FSL FILM surface autocorrelation smoothing is not reproduced."
        ),
    }
    (a.output_dir / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
