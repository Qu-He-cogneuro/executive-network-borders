#!/usr/bin/env python3
"""Event-related CARIT GLM at exact refined-border surface vertices.

The implementation mirrors the central HCP/FEAT ingredients without requiring
FSL: double-gamma HRF and temporal derivative, 12 movement regressors, a
200-second high-pass DCT basis, and vertex-wise AR(1) prewhitening.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import re
import warnings
import zipfile
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.stats import gamma, t as student_t

MASKS = {
    "updating": "unique_nb_sigvertx_p0.05FDR.dscalar.nii",
    "inhibition": "unique_ss_sigvertx_p0.05FDR.dscalar.nii",
    "switching": "unique_ts_sigvertx_p0.05FDR.dscalar.nii",
}
PHENO = [
    "id_event",
    "id",
    "event",
    "study",
    "days_from_V1",
    "age_open",
    "sex",
    "site",
    "Memory_Tr35_80y",
    "FluidIQ_Tr35_80y",
    "CrystIQ_Tr35_80y",
    "tlbx_fica_uncorrected_standard_score",
]


def args():
    p = argparse.ArgumentParser()
    p.add_argument("--archive-dir", type=Path, required=True)
    p.add_argument("--mask-dir", type=Path, required=True)
    p.add_argument("--phenotypes", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--highpass-seconds", type=float, default=200.0)
    p.add_argument("--limit", type=int)
    return p.parse_args()


def read_events(raw: bytes) -> np.ndarray:
    text = raw.decode().strip()
    if not text:
        return np.empty((0, 3))
    return np.loadtxt(io.StringIO(text), ndmin=2)


def double_gamma_hrf(dt: float, duration: float = 32.0):
    time = np.arange(0, duration, dt)
    values = gamma.pdf(time, 6) - gamma.pdf(time, 16) / 6.0
    return values / values.sum()


def event_regressor(events, ntime: int, tr: float, oversample: int = 16):
    dt = tr / oversample
    neural = np.zeros(ntime * oversample)
    for onset, duration, amplitude in events:
        start = max(0, int(round(onset / dt)))
        stop = min(len(neural), max(start + 1, int(round((onset + duration) / dt))))
        neural[start:stop] += amplitude
    convolved = np.convolve(neural, double_gamma_hrf(dt))[: len(neural)]
    return convolved[np.arange(ntime) * oversample]


def dct_highpass(ntime: int, tr: float, cutoff: float):
    n_terms = int(np.floor(2 * ntime * tr / cutoff))
    time = np.arange(ntime)
    return (
        np.column_stack([np.cos(np.pi * (time + 0.5) * k / ntime) for k in range(1, n_terms + 1)])
        if n_terms
        else np.empty((ntime, 0))
    )


def build_design(events, movement, ntime, tr, cutoff):
    names, columns = [], []
    for condition in ("goHit", "nogoCR", "nogoFA"):
        canonical = event_regressor(events[condition], ntime, tr)
        derivative = np.gradient(canonical, tr)
        # Residualize the derivative against its canonical regressor.
        denom = canonical @ canonical
        if denom > 0:
            derivative = derivative - canonical * (canonical @ derivative / denom)
        if np.std(canonical) > 1e-10:
            columns.append(canonical)
            names.append(condition)
        if np.std(derivative) > 1e-10:
            columns.append(derivative)
            names.append(condition + "_derivative")
    movement = np.asarray(movement, float)
    movement -= np.nanmean(movement, axis=0)
    scale = np.nanstd(movement, axis=0)
    keep_motion = scale > 1e-10
    movement = movement[:, keep_motion] / scale[keep_motion]
    kept_indices = np.flatnonzero(keep_motion)
    columns.extend(movement.T)
    names.extend([f"motion_{i+1:02d}" for i in kept_indices])
    hp = dct_highpass(ntime, tr, cutoff)
    columns.extend(hp.T)
    names.extend([f"highpass_dct_{i+1}" for i in range(hp.shape[1])])
    columns.append(np.ones(ntime))
    names.append("intercept")
    # Some releases contain duplicated (not merely constant) nuisance
    # regressors. Preserve task columns first and retain each subsequent column
    # only when it increases design rank.
    kept_columns, kept_names = [], []
    current_rank = 0
    for column, name in zip(columns, names):
        candidate = np.column_stack(kept_columns + [column])
        candidate_rank = np.linalg.matrix_rank(candidate)
        if candidate_rank > current_rank:
            kept_columns.append(column)
            kept_names.append(name)
            current_rank = candidate_rank
    return np.column_stack(kept_columns), kept_names


def ar1_gls(y: np.ndarray, x: np.ndarray, contrast: np.ndarray):
    pinv = np.linalg.pinv(x)
    residual = y - x @ (pinv @ y)
    numerator = np.sum(residual[1:] * residual[:-1], axis=0)
    denominator = np.sum(residual[:-1] ** 2, axis=0)
    rho = np.clip(
        np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0),
        -0.8,
        0.8,
    )
    betas, cope, variance, tstat, pvalue = [], [], [], [], []
    for vertex in range(y.shape[1]):
        r = rho[vertex]
        yw = y[1:, vertex] - r * y[:-1, vertex]
        xw = x[1:] - r * x[:-1]
        xtx_inv = np.linalg.pinv(xw.T @ xw)
        beta = xtx_inv @ xw.T @ yw
        resid = yw - xw @ beta
        dof = max(1, len(yw) - np.linalg.matrix_rank(xw))
        sigma2 = float(resid @ resid / dof)
        c = float(contrast @ beta)
        var = float(sigma2 * contrast @ xtx_inv @ contrast)
        t = c / math.sqrt(var) if var > 0 else np.nan
        p = float(2 * student_t.sf(abs(t), dof)) if np.isfinite(t) else np.nan
        betas.append(beta)
        cope.append(c)
        variance.append(var)
        tstat.append(t)
        pvalue.append(p)
    return {
        "beta": np.column_stack(betas),
        "cope": np.asarray(cope),
        "variance": np.asarray(variance),
        "t": np.asarray(tstat),
        "p": np.asarray(pvalue),
        "rho": rho,
    }


def mask_indices(mask_dir: Path):
    out, reference_axis = {}, None
    for target, filename in MASKS.items():
        img = nib.load(mask_dir / filename)
        axis = img.header.get_axis(1)
        values = np.asarray(img.dataobj)[0] > 0
        if reference_axis is None:
            reference_axis = axis
        target_indices = {}
        for structure, slc, subaxis in axis.iter_structures():
            if "CORTEX" not in structure:
                continue
            local = np.flatnonzero(values[slc])
            hemi = "L" if structure.endswith("_LEFT") else "R"
            target_indices[hemi] = {
                "dense_index": np.arange(axis.size)[slc][local],
                "vertex_32k": np.asarray(subaxis.vertex)[local],
            }
        out[target] = target_indices
    return out, reference_axis


def phenotype_table(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        headers = next(csv.reader(f))
    mapping = {h.split(" - ", 1)[0]: h for h in headers}
    data = pd.read_csv(path, usecols=[mapping[x] for x in PHENO], low_memory=False)
    return data.rename(columns={mapping[x]: x for x in PHENO})


def archive_id(path: Path):
    match = re.match(r"(HCA\d+)_(V\d+)_MR_TaskFmriRecommended\.zip", path.name)
    if not match:
        raise ValueError(path.name)
    return match.group(1), match.group(2), f"{match.group(1)}_{match.group(2)}"


def main():
    a = args()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    masks, mask_axis = mask_indices(a.mask_dir)
    all_dense = np.unique(
        np.concatenate(
            [info["dense_index"] for target in masks.values() for info in target.values()]
        )
    )
    column_lookup = {int(dense): i for i, dense in enumerate(all_dense)}
    archives = sorted(a.archive_dir.glob("*_MR_TaskFmriRecommended.zip"))
    if a.limit:
        archives = archives[: a.limit]
    vertices, sessions, failures = [], [], []
    for count, archive in enumerate(archives, 1):
        subject, visit, id_event = archive_id(archive)
        try:
            with zipfile.ZipFile(archive) as zf:
                dtname = next(
                    n
                    for n in zf.namelist()
                    if n.endswith(
                        "tfMRI_CARIT_PA_Atlas_MSMAll_hp0_clean_rclean_tclean.dtseries.nii"
                    )
                )
                base = dtname.rsplit("/", 1)[0]
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    image = nib.Cifti2Image.from_bytes(zf.read(dtname))
                ntime = image.shape[0]
                series_axis = image.header.get_axis(0)
                tr = float(series_axis.step)
                # NIfTI ArrayProxy does not support column-wise fancy indexing.
                # Materialize one 290x91k run, immediately retain only ~166 ROI
                # vertices, and release the dense array at the end of the loop.
                y = np.asanyarray(image.dataobj, dtype=np.float32)[:, all_dense].astype(float)
                go_member = (
                    f"{base}/EVs/goHit.txt"
                    if f"{base}/EVs/goHit.txt" in zf.namelist()
                    else f"{base}/EVs/go.txt"
                )
                events = {
                    "goHit": read_events(zf.read(go_member)),
                    "nogoCR": read_events(zf.read(f"{base}/EVs/nogoCR.txt")),
                    "nogoFA": read_events(zf.read(f"{base}/EVs/nogoFA.txt")),
                }
                go_event_file = Path(go_member).name
                movement = np.loadtxt(
                    io.StringIO(zf.read(f"{base}/Movement_Regressors.txt").decode())
                )
                relative_rms = np.loadtxt(
                    io.StringIO(zf.read(f"{base}/Movement_RelativeRMS.txt").decode())
                )
            x, names = build_design(events, movement, ntime, tr, a.highpass_seconds)
            contrast = np.zeros(len(names))
            contrast[names.index("nogoCR")] = 1
            contrast[names.index("goHit")] = -1
            fit = ar1_gls(y, x, contrast)
            design_corr = float(
                np.corrcoef(x[:, names.index("goHit")], x[:, names.index("nogoCR")])[0, 1]
            )
            for target, hemispheres in masks.items():
                for hemi, info in hemispheres.items():
                    positions = np.asarray(
                        [column_lookup[int(index)] for index in info["dense_index"]]
                    )
                    for pos, dense_index, vertex in zip(
                        positions, info["dense_index"], info["vertex_32k"]
                    ):
                        vertices.append(
                            {
                                "subject": subject,
                                "visit": visit,
                                "id_event": id_event,
                                "target": target,
                                "hemisphere": hemi,
                                "dense_index": int(dense_index),
                                "vertex_32k": int(vertex),
                                "cope_scaled": fit["cope"][pos],
                                "psc_nogo_minus_go": fit["cope"][pos] / 100.0,
                                "variance_scaled": fit["variance"][pos],
                                "t": fit["t"][pos],
                                "p_vertex": fit["p"][pos],
                                "ar1_rho": fit["rho"][pos],
                            }
                        )
                    sessions.append(
                        {
                            "subject": subject,
                            "visit": visit,
                            "id_event": id_event,
                            "target": target,
                            "hemisphere": hemi,
                            "psc_nogo_minus_go": float(np.nanmean(fit["cope"][positions]) / 100),
                            "vertex_sd_psc": float(np.nanstd(fit["cope"][positions], ddof=1) / 100),
                            "mean_ar1_rho": float(np.nanmean(fit["rho"][positions])),
                            "n_vertices": int(len(positions)),
                            "n_timepoints": ntime,
                            "tr": tr,
                            "n_go_hit": int(len(events["goHit"])),
                            "go_event_file": go_event_file,
                            "n_nogo_cr": int(len(events["nogoCR"])),
                            "n_nogo_fa": int(len(events["nogoFA"])),
                            "mean_relative_rms": float(np.mean(relative_rms)),
                            "max_relative_rms": float(np.max(relative_rms)),
                            "mean_dense_signal": float(np.nanmean(y[:, positions])),
                            "design_go_nogo_correlation": design_corr,
                            "design_condition_number": float(np.linalg.cond(x)),
                            "design_rank": int(np.linalg.matrix_rank(x)),
                            "design_columns": int(x.shape[1]),
                        }
                    )
        except Exception as exc:
            failures.append({"archive": str(archive), "error": repr(exc)})
        if count % 10 == 0:
            print(f"Processed {count}/{len(archives)} CARIT archives", flush=True)

    vertex_df = pd.DataFrame(vertices)
    session_df = pd.DataFrame(sessions)
    vertex_df.to_csv(a.output_dir / "carit_vertex_glm.tsv", sep="\t", index=False)
    if session_df.empty:
        summary = {"archives": len(archives), "successful": 0, "failures": failures}
        (a.output_dir / "carit_glm_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        raise SystemExit(json.dumps(summary, indent=2))
    session_df = session_df.merge(
        phenotype_table(a.phenotypes), on="id_event", how="left", validate="many_to_one"
    )
    session_df["time_years"] = pd.to_numeric(session_df["days_from_V1"], errors="coerce") / 365.25
    session_df.to_csv(a.output_dir / "carit_refined_roi_glm.tsv", sep="\t", index=False)
    summary = {
        "archives": len(archives),
        "successful": int(session_df.id_event.nunique()),
        "failures": failures,
        "vertices_modelled": int(len(all_dense)),
        "contrast": "NoGo correct rejection minus Go hit",
        "psc_conversion": "cope / 100 because dense series are scaled to mean 10,000",
        "model": "double-gamma HRF + derivative; 12 motion; DCT high-pass 200s; vertex-wise AR(1) GLS",
        "important_difference_from_FILM": "DCT high-pass and AR(1) GLS approximate, but do not reproduce, FSL FILM surface autocorrelation smoothing",
    }
    (a.output_dir / "carit_glm_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
