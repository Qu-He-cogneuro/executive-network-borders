#!/usr/bin/env python3
"""HCP-YA split-run pilot at the refined executive border targets.

Task: vertex-wise AR(1) GLM for WM 2-back > 0-back, separately for LR/RL.
Rest: target-to-network correlations for four runs and connectivity fingerprints.
The script reads directly from HCP recommended ZIP archives.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import sys
import warnings
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from scipy.stats import pearsonr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_carit_refined_vertex_glm import (  # noqa: E402
    ar1_gls,
    dct_highpass,
    event_regressor,
    mask_indices,
    read_events,
)

NETWORK_FILES = {
    "Default": "CAB-NP_V210version_DMN.plabel.nii",
    "Cingulo-Opercular": "CAB-NP_V210version_CON.plabel.nii",
    "Dorsal-attention": "CAB-NP_V210version_DAN.plabel.nii",
}
MATCH = {
    "updating": "Default",
    "inhibition": "Cingulo-Opercular",
    "switching": "Dorsal-attention",
}
COLORS = {"updating": "#D95F02", "inhibition": "#1B9E77", "switching": "#5E3C99"}


def cli():
    p = argparse.ArgumentParser()
    p.add_argument("--hcp-dir", type=Path, required=True)
    p.add_argument("--mask-dir", type=Path, required=True)
    p.add_argument("--network-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--skip-task", action="store_true")
    p.add_argument("--skip-rest", action="store_true")
    p.add_argument(
        "--task-tr",
        type=float,
        default=0.72,
        help=(
            "Task-fMRI repetition time in seconds. HCP-YA 3T task data use "
            "TR=0.72 s, while some repackaged CIFTI headers expose a generic "
            "1.0-s series step and must not be trusted for event timing."
        ),
    )
    p.add_argument("--limit", type=int)
    return p.parse_args()


def subject_from_zip(path):
    m = re.match(r"(\d+)_", path.name)
    if not m:
        raise ValueError(path)
    return m.group(1)


def build_wm_design(events, movement, ntime, tr, cutoff=200.0):
    columns, names = [], []
    for condition in events:
        canonical = event_regressor(events[condition], ntime, tr)
        derivative = np.gradient(canonical, tr)
        denom = canonical @ canonical
        if denom:
            derivative -= canonical * (canonical @ derivative / denom)
        columns.extend([canonical, derivative])
        names.extend([condition, condition + "_derivative"])
    movement = np.asarray(movement, float)
    movement -= movement.mean(axis=0)
    sd = movement.std(axis=0)
    movement = movement[:, sd > 1e-10] / sd[sd > 1e-10]
    columns.extend(movement.T)
    names.extend([f"motion_{x:02d}" for x in range(movement.shape[1])])
    hp = dct_highpass(ntime, tr, cutoff)
    columns.extend(hp.T)
    names.extend([f"highpass_{x + 1}" for x in range(hp.shape[1])])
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
    return np.column_stack(kept), kept_names


def target_dense_indices(mask_dir):
    masks, _ = mask_indices(mask_dir)
    return {
        target: np.concatenate([x["dense_index"] for x in hemis.values()])
        for target, hemis in masks.items()
    }


def run_task(archives, targets, task_tr=0.72):
    union = np.unique(np.concatenate(list(targets.values())))
    lookup = {int(x): i for i, x in enumerate(union)}
    rows, failures = [], []
    conditions = [
        "0bk_body",
        "0bk_faces",
        "0bk_places",
        "0bk_tools",
        "2bk_body",
        "2bk_faces",
        "2bk_places",
        "2bk_tools",
    ]
    for archive in archives:
        subject = subject_from_zip(archive)
        try:
            with zipfile.ZipFile(archive) as zf:
                names = zf.namelist()
                for direction in ("LR", "RL"):
                    suffix = (
                        f"tfMRI_WM_{direction}/"
                        f"tfMRI_WM_{direction}_Atlas_MSMAll_hp0_clean_rclean_tclean.dtseries.nii"
                    )
                    dtname = next(n for n in names if n.endswith(suffix))
                    base = dtname.rsplit("/", 1)[0]
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        image = nib.Cifti2Image.from_bytes(zf.read(dtname))
                    y = np.asarray(image.dataobj, dtype=np.float32)[:, union].astype(float)
                    ntime = y.shape[0]
                    header_tr = float(image.header.get_axis(0).step)
                    tr = float(task_tr)
                    events = {c: read_events(zf.read(f"{base}/EVs/{c}.txt")) for c in conditions}
                    motion = np.loadtxt(
                        io.StringIO(zf.read(f"{base}/Movement_Regressors.txt").decode())
                    )
                    rms = np.loadtxt(
                        io.StringIO(zf.read(f"{base}/Movement_RelativeRMS.txt").decode())
                    )
                    x, design_names = build_wm_design(events, motion, ntime, tr)
                    contrast = np.zeros(len(design_names))
                    for name in design_names:
                        if name.startswith("2bk_") and not name.endswith("_derivative"):
                            contrast[design_names.index(name)] = 0.25
                        if name.startswith("0bk_") and not name.endswith("_derivative"):
                            contrast[design_names.index(name)] = -0.25
                    fit = ar1_gls(y, x, contrast)
                    for target, dense in targets.items():
                        pos = np.array([lookup[int(v)] for v in dense])
                        rows.append(
                            {
                                "subject": subject,
                                "run": direction,
                                "target": target,
                                "psc_2back_minus_0back": float(fit["cope"][pos].mean() / 100),
                                "vertex_sd_psc": float(fit["cope"][pos].std(ddof=1) / 100),
                                "n_vertices": len(pos),
                                "mean_ar1": float(fit["rho"][pos].mean()),
                                "mean_relative_rms": float(np.mean(rms)),
                                "design_rank": int(np.linalg.matrix_rank(x)),
                                "design_columns": x.shape[1],
                                "task_tr_seconds": tr,
                                "cifti_header_step": header_tr,
                            }
                        )
                    del image, y
        except Exception as exc:
            failures.append({"archive": str(archive), "error": repr(exc)})
        print(f"Task {subject}", flush=True)
    return pd.DataFrame(rows), failures


def network_vertex_sets(network_dir):
    out = {}
    for network, filename in NETWORK_FILES.items():
        img = nib.load(network_dir / filename)
        labels = img.header.get_axis(0).label[0]
        code = next(k for k, v in labels.items() if v[0] == network)
        parcel_axis = img.header.get_axis(1)
        selected = np.flatnonzero(np.asarray(img.dataobj)[0] == code)
        vertices = {"LEFT": [], "RIGHT": []}
        for idx in selected:
            for structure, values in parcel_axis.vertices[idx].items():
                hemi = "LEFT" if structure.endswith("LEFT") else "RIGHT"
                vertices[hemi].extend(np.asarray(values, int).tolist())
        out[network] = {h: np.unique(v) for h, v in vertices.items()}
    return out


def vertex_to_dense(axis):
    mapping = {}
    for structure, slc, subaxis in axis.iter_structures():
        if "CORTEX" not in structure:
            continue
        hemi = "LEFT" if structure.endswith("LEFT") else "RIGHT"
        for dense, vertex in zip(np.arange(axis.size)[slc], subaxis.vertex):
            mapping[(hemi, int(vertex))] = int(dense)
    return mapping


def run_rest(archives, targets, network_vertices):
    rows, failures = [], []
    for archive in archives:
        subject = subject_from_zip(archive)
        try:
            with zipfile.ZipFile(archive) as zf:
                dtfiles = sorted(
                    n
                    for n in zf.namelist()
                    if re.search(
                        r"rfMRI_REST[12]_(LR|RL)_Atlas_MSMAll_hp(?:0|2000)_clean"
                        r"_rclean_tclean\.dtseries\.nii$",
                        n,
                    )
                )
                for dtname in dtfiles:
                    run = re.search(r"(REST[12]_(?:LR|RL))", dtname).group(1)
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        image = nib.Cifti2Image.from_bytes(zf.read(dtname))
                    axis = image.header.get_axis(1)
                    vmap = vertex_to_dense(axis)
                    network_dense = {}
                    for network, hemis in network_vertices.items():
                        network_dense[network] = np.unique(
                            np.concatenate(
                                [
                                    [
                                        vmap[(hemi, int(v))]
                                        for v in vertices
                                        if (hemi, int(v)) in vmap
                                    ]
                                    for hemi, vertices in hemis.items()
                                ]
                            )
                        ).astype(int)
                    all_indices = np.unique(
                        np.concatenate(list(targets.values()) + list(network_dense.values()))
                    )
                    lookup = {int(x): i for i, x in enumerate(all_indices)}
                    y = np.asarray(image.dataobj, dtype=np.float32)[:, all_indices].astype(float)
                    y -= y.mean(axis=0)
                    time = np.linspace(-1, 1, y.shape[0])
                    xtrend = np.column_stack([np.ones(y.shape[0]), time])
                    y -= xtrend @ (np.linalg.pinv(xtrend) @ y)
                    for target, dense in targets.items():
                        target_ts = y[:, [lookup[int(v)] for v in dense]].mean(axis=1)
                        zs = {}
                        for network, net_dense in network_dense.items():
                            network_ts = y[:, [lookup[int(v)] for v in net_dense]].mean(axis=1)
                            r = np.corrcoef(target_ts, network_ts)[0, 1]
                            zs[network] = float(np.arctanh(np.clip(r, -0.999999, 0.999999)))
                            rows.append(
                                {
                                    "subject": subject,
                                    "run": run,
                                    "target": target,
                                    "network": network,
                                    "fisher_z": zs[network],
                                    "n_target_vertices": len(dense),
                                    "n_network_vertices": len(net_dense),
                                }
                            )
                        match = MATCH[target]
                        rows.append(
                            {
                                "subject": subject,
                                "run": run,
                                "target": target,
                                "network": "MATCH_SPECIFICITY",
                                "fisher_z": zs[match]
                                - np.mean([v for k, v in zs.items() if k != match]),
                                "n_target_vertices": len(dense),
                                "n_network_vertices": np.nan,
                            }
                        )
                    del image, y
        except Exception as exc:
            failures.append({"archive": str(archive), "error": repr(exc)})
        print(f"Rest {subject}", flush=True)
    return pd.DataFrame(rows), failures


def icc_a1(matrix):
    x = np.asarray(matrix, float)
    x = x[np.isfinite(x).all(axis=1)]
    n, k = x.shape
    if n < 3:
        return np.nan
    grand = x.mean()
    msr = k * np.sum((x.mean(1) - grand) ** 2) / (n - 1)
    msc = n * np.sum((x.mean(0) - grand) ** 2) / (k - 1)
    resid = x - x.mean(1, keepdims=True) - x.mean(0, keepdims=True) + grand
    mse = np.sum(resid**2) / ((n - 1) * (k - 1))
    return float((msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n))


def reliability_table(task, rest):
    rows = []
    if not task.empty:
        for target, g in task.groupby("target"):
            p = g.pivot(index="subject", columns="run", values="psc_2back_minus_0back")
            r, pv = pearsonr(p.LR, p.RL) if len(p) >= 2 else (np.nan, np.nan)
            rows.append(
                {
                    "modality": "WM 2-back>0-back",
                    "feature": target,
                    "comparison": "LR vs RL",
                    "n": len(p),
                    "pearson_r": r,
                    "pearson_p": pv,
                    "icc_a1": icc_a1(p[["LR", "RL"]]),
                }
            )
    if not rest.empty:
        for (target, network), g in rest.groupby(["target", "network"]):
            p = g.pivot(index="subject", columns="run", values="fisher_z")
            for a, b, label in [
                ("REST1_LR", "REST1_RL", "REST1 LR vs RL"),
                ("REST2_LR", "REST2_RL", "REST2 LR vs RL"),
            ]:
                q = p[[a, b]].dropna()
                r, pv = pearsonr(q[a], q[b]) if len(q) >= 2 else (np.nan, np.nan)
                rows.append(
                    {
                        "modality": "rest connectivity",
                        "feature": f"{target}:{network}",
                        "comparison": label,
                        "n": len(q),
                        "pearson_r": r,
                        "pearson_p": pv,
                        "icc_a1": icc_a1(q),
                    }
                )
            s = pd.DataFrame(
                {
                    "REST1": p[["REST1_LR", "REST1_RL"]].mean(axis=1),
                    "REST2": p[["REST2_LR", "REST2_RL"]].mean(axis=1),
                }
            ).dropna()
            r, pv = pearsonr(s.REST1, s.REST2) if len(s) >= 2 else (np.nan, np.nan)
            rows.append(
                {
                    "modality": "rest connectivity",
                    "feature": f"{target}:{network}",
                    "comparison": "REST1 vs REST2",
                    "n": len(s),
                    "pearson_r": r,
                    "pearson_p": pv,
                    "icc_a1": icc_a1(s),
                }
            )
    return pd.DataFrame(rows)


def poster_plot(task, rest, reliability, output):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), constrained_layout=True)
    if not task.empty:
        ax = axes[0, 0]
        p = task.pivot_table(
            index=["subject", "target"], columns="run", values="psc_2back_minus_0back"
        ).reset_index()
        for target, g in p.groupby("target"):
            ax.scatter(g.LR, g.RL, s=45, color=COLORS[target], label=target, alpha=0.85)
        lim = [min(p.LR.min(), p.RL.min()), max(p.LR.max(), p.RL.max())]
        ax.plot(lim, lim, "--", color=".5")
        ax.set(
            xlabel="LR run (% signal)",
            ylabel="RL run (% signal)",
            title="A  WM split-run repeatability",
        )
        ax.legend(frameon=False)
        ax = axes[0, 1]
        means = task.groupby(["target", "run"]).psc_2back_minus_0back.mean().unstack()
        ses = task.groupby(["target", "run"]).psc_2back_minus_0back.sem().unstack()
        x = np.arange(3)
        for j, run in enumerate(["LR", "RL"]):
            ax.bar(
                x + (j - 0.5) * 0.28,
                means.loc[list(COLORS), run],
                0.28,
                yerr=ses.loc[list(COLORS), run],
                label=run,
                color=["#F4A582", "#92C5DE"][j],
                capsize=3,
            )
        ax.set_xticks(x, list(COLORS), rotation=15)
        ax.axhline(0, color=".4", lw=0.8)
        ax.set(ylabel="% signal, 2-back − 0-back", title="B  Target response (mean ± SEM)")
        ax.legend(frameon=False)
    if not rest.empty:
        ax = axes[1, 0]
        averaged = (
            rest[rest.network != "MATCH_SPECIFICITY"]
            .groupby(["target", "network"])
            .fisher_z.mean()
            .unstack()
        )
        display = averaged.loc[list(COLORS), list(NETWORK_FILES)].to_numpy()
        image = ax.imshow(display, cmap="RdBu_r", aspect="auto")
        ax.set_xticks(range(3), ["DMN", "CON", "DAN"])
        ax.set_yticks(range(3), list(COLORS))
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{display[i, j]:.2f}", ha="center", va="center")
        ax.set_title("C  Four-run mean target connectivity")
        fig.colorbar(image, ax=ax, label="Fisher z", shrink=0.8)
        ax = axes[1, 1]
        r = reliability[
            (reliability.modality == "rest connectivity")
            & reliability.feature.str.endswith("MATCH_SPECIFICITY")
            & (reliability.comparison == "REST1 vs REST2")
        ].copy()
        r["target"] = r.feature.str.split(":").str[0]
        ax.bar(r.target, r.icc_a1, color=[COLORS[x] for x in r.target])
        ax.axhline(0.5, ls="--", color=".4", lw=1)
        ax.set_ylim(-1, 1)
        ax.set(ylabel="ICC(A,1)", title="D  Rest session reliability of network specificity")
    fig.suptitle("HCP-YA refined border-target split-run pilot (n=11)", fontsize=16, weight="bold")
    fig.savefig(output, dpi=300, bbox_inches="tight")
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def main():
    a = cli()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    targets = target_dense_indices(a.mask_dir)
    task_archives = sorted(a.hcp_dir.glob("*_Task3TRecommended.zip"))
    rest_archives = sorted(a.hcp_dir.glob("*_Rest3TRecommended.zip"))
    if a.limit:
        task_archives, rest_archives = task_archives[: a.limit], rest_archives[: a.limit]
    task, task_fail = (
        (pd.DataFrame(), []) if a.skip_task else run_task(task_archives, targets, task_tr=a.task_tr)
    )
    networks = network_vertex_sets(a.network_dir)
    rest, rest_fail = (
        (pd.DataFrame(), []) if a.skip_rest else run_rest(rest_archives, targets, networks)
    )
    task.to_csv(a.output_dir / "hcp_wm_splitrun.tsv", sep="\t", index=False)
    rest.to_csv(a.output_dir / "hcp_rest_runwise_connectivity.tsv", sep="\t", index=False)
    reliability = reliability_table(task, rest)
    reliability.to_csv(a.output_dir / "hcp_splitrun_reliability.tsv", sep="\t", index=False)
    poster_plot(task, rest, reliability, a.output_dir / "poster_hcp_splitrun_pilot.png")
    summary = {
        "task_subjects": int(task.subject.nunique()) if not task.empty else 0,
        "rest_subjects": int(rest.subject.nunique()) if not rest.empty else 0,
        "task_failures": task_fail,
        "rest_failures": rest_fail,
        "interpretation": [
            "WM 2-back>0-back is an independent updating/control-demand test.",
            "Rest analyses quantify measurement reliability of fixed group masks, not individual border-location stability.",
            "n=11 estimates are descriptive pilot results with wide uncertainty.",
        ],
    }
    (a.output_dir / "hcp_splitrun_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
