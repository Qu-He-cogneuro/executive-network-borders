#!/usr/bin/env python3
"""Archive-native AABC pilot analysis.

Reads CIFTI IDPs directly from AABC ``*_MR_ProcIDP.zip`` archives.  Nothing
is extracted to disk.  It projects the independently defined Assem et al.
task-unique masks into the AABC HCP-MMP1.0 parcels, extracts ASL and functional
metrics, joins longitudinal phenotypes, and writes analysis-ready tables.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import logging
import re
import warnings
import zipfile
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

logging.getLogger("nibabel").setLevel(logging.ERROR)

TARGETS = {
    "updating": ("unique_nb_sigvertx_p0.05FDR.dscalar.nii", "Default"),
    "inhibition": ("unique_ss_sigvertx_p0.05FDR.dscalar.nii", "Cingulo-Opercular"),
    "switching": ("unique_ts_sigvertx_p0.05FDR.dscalar.nii", "Dorsal-attention"),
}
NETWORKS = ["Default", "Cingulo-Opercular", "Dorsal-attention"]
MEMBERS = {
    "carit_cv": ("tfMRI_CARIT_PA_", "_with_Atlas_ROIs_cv.pconn.nii"),
    "rest_cv": ("rfMRI_REST_", "_with_Atlas_ROIs_cv.pconn.nii"),
    "carit_amp": ("tfMRI_CARIT_PA_", "_with_Atlas_ROIs_amps.pscalar.nii"),
    "cbf": ("pvcorr_perfusion_calib_", "_with_Atlas_ROIs.pscalar.nii"),
    "att": ("pvcorr_arrival_", "_with_Atlas_ROIs.pscalar.nii"),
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
    "tlbx_dccs_uncorrected_standard_score",
    "tlbx_fica_uncorrected_standard_score",
    "tlbx_lswm_uncorrected_standard_score",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--archive-dir", type=Path, required=True)
    p.add_argument("--assem-dir", type=Path, required=True)
    p.add_argument("--area-table", type=Path, required=True)
    p.add_argument("--phenotypes", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    return p.parse_args()


def cifti_from_bytes(raw: bytes) -> nib.Cifti2Image:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return nib.Cifti2Image.from_bytes(raw)


def find_member(zf: zipfile.ZipFile, starts: str, ends: str) -> str:
    hits = [
        n for n in zf.namelist() if Path(n).name.startswith(starts) and Path(n).name.endswith(ends)
    ]
    if len(hits) != 1:
        raise ValueError(f"Expected one {starts}*{ends}; found {len(hits)}")
    return hits[0]


def load_zip_cifti(zf: zipfile.ZipFile, key: str) -> nib.Cifti2Image:
    return cifti_from_bytes(zf.read(find_member(zf, *MEMBERS[key])))


def mask_vertices(path: Path) -> dict[str, set[int]]:
    img = nib.load(path)
    data = np.asarray(img.dataobj)[0]
    axis = img.header.get_axis(1)
    out: dict[str, set[int]] = {}
    for structure, slc, subaxis in axis.iter_structures():
        if "CORTEX" not in structure:
            continue
        selected = np.asarray(subaxis.vertex)[data[slc] > 0]
        out[structure] = set(map(int, selected))
    return out


def parcel_overlap(parcel_axis, selected: dict[str, set[int]]) -> tuple[np.ndarray, np.ndarray]:
    overlap = np.zeros(parcel_axis.size, dtype=float)
    nverts = np.zeros(parcel_axis.size, dtype=int)
    for i, parcel in enumerate(parcel_axis.vertices):
        for structure, vertices in parcel.items():
            if "CORTEX" not in structure:
                continue
            values = np.asarray(vertices, dtype=int)
            nverts[i] += values.size
            overlap[i] += sum(int(v) in selected.get(structure, set()) for v in values)
    fraction = np.divide(overlap, nverts, out=np.zeros_like(overlap), where=nverts > 0)
    return overlap, fraction


def weighted_scalar(values: np.ndarray, weights: np.ndarray) -> float:
    ok = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    return float(np.average(values[ok], weights=weights[ok])) if ok.any() else np.nan


def weighted_coupling(matrix: np.ndarray, weights: np.ndarray, destination: np.ndarray) -> float:
    sources = weights > 0
    destination = destination & ~sources
    if not sources.any() or not destination.any():
        return np.nan
    block = matrix[np.ix_(sources, destination)]
    source_means = np.nanmean(block, axis=1)
    return weighted_scalar(source_means, weights[sources])


def get_data(img: nib.Cifti2Image) -> np.ndarray:
    return np.asarray(img.dataobj, dtype=float).squeeze()


def archive_session(path: Path) -> tuple[str, str, str]:
    m = re.match(r"(?P<subject>HCA\d+)_(?P<visit>V\d+)_MR_ProcIDP\.zip$", path.name)
    if not m:
        raise ValueError(f"Unexpected archive name: {path.name}")
    subject, visit = m.group("subject"), m.group("visit")
    return subject, visit, f"{subject}_{visit}"


def read_pheno(path: Path) -> pd.DataFrame:
    with path.open(encoding="utf-8-sig", newline="") as f:
        headers = next(csv.reader(f))
    base_to_full = {h.split(" - ", 1)[0]: h for h in headers}
    missing = [c for c in PHENO if c not in base_to_full]
    if missing:
        raise ValueError(f"Missing phenotype columns: {missing}")
    use = [base_to_full[c] for c in PHENO]
    df = pd.read_csv(path, usecols=use, low_memory=False)
    df = df.rename(columns={base_to_full[c]: c for c in PHENO})
    return df


def main() -> None:
    a = parse_args()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    archives = sorted(a.archive_dir.glob("*_MR_ProcIDP.zip"))
    if not archives:
        raise SystemExit("No ProcIDP archives found")

    with zipfile.ZipFile(archives[0]) as zf:
        representative = load_zip_cifti(zf, "carit_cv")
    parcel_axis = representative.header.get_axis(0)
    parcel_names = np.asarray(parcel_axis.name, dtype=str)

    areas = pd.read_csv(a.area_table)
    if len(areas) != len(parcel_names):
        raise ValueError("Area table and CIFTI have different parcel counts")
    table_names = areas["Brain Area"].astype(str).str.replace("_", "-", regex=False).to_numpy()
    cifti_names = np.char.replace(parcel_names, "_", "-")
    if not np.array_equal(table_names, cifti_names):
        raise ValueError("Area table order does not match CIFTI parcel order")
    network_masks = {
        network: pd.to_numeric(areas[network], errors="coerce").fillna(0).to_numpy() > 0
        for network in NETWORKS
    }

    weights: dict[str, np.ndarray] = {}
    weight_rows = []
    task_shift_dir = a.assem_dir / "Results" / "task_shifts"
    for target, (filename, matching_network) in TARGETS.items():
        counts, fraction = parcel_overlap(parcel_axis, mask_vertices(task_shift_dir / filename))
        weights[target] = counts  # vertex-count weighting preserves the original mask.
        for i in np.flatnonzero(counts):
            weight_rows.append(
                {
                    "target": target,
                    "matching_network": matching_network,
                    "parcel_index": i + 1,
                    "parcel": parcel_names[i],
                    "overlap_vertices": int(counts[i]),
                    "parcel_fraction_in_mask": float(fraction[i]),
                }
            )
    weight_df = pd.DataFrame(weight_rows)
    weight_df.to_csv(a.output_dir / "target_parcel_weights.tsv", sep="\t", index=False)

    rows, failures = [], []
    for number, archive in enumerate(archives, start=1):
        subject, visit, session = archive_session(archive)
        try:
            with zipfile.ZipFile(archive) as zf:
                values = {}
                for key in MEMBERS:
                    try:
                        values[key] = get_data(load_zip_cifti(zf, key))
                    except ValueError as exc:
                        values[key] = (
                            np.full((379, 379), np.nan)
                            if key.endswith("_cv")
                            else np.full(379, np.nan)
                        )
                        failures.append(
                            {"archive": str(archive), "modality": key, "error": repr(exc)}
                        )
            if values["carit_cv"].shape != (379, 379):
                raise ValueError(f"Unexpected connectivity shape {values['carit_cv'].shape}")
            for target, (_, matching_network) in TARGETS.items():
                row = {
                    "subject": subject,
                    "visit": visit,
                    "id_event": session,
                    "target": target,
                    "matching_network": matching_network,
                    "carit_amplitude": weighted_scalar(values["carit_amp"], weights[target]),
                    "cbf_pvcorr": weighted_scalar(values["cbf"], weights[target]),
                    "att_pvcorr": weighted_scalar(values["att"], weights[target]),
                }
                for modality in ("carit_cv", "rest_cv"):
                    for network in NETWORKS:
                        row[f"{modality}_to_{network}"] = weighted_coupling(
                            values[modality], weights[target], network_masks[network]
                        )
                    match = row[f"{modality}_to_{matching_network}"]
                    others = [row[f"{modality}_to_{n}"] for n in NETWORKS if n != matching_network]
                    row[f"{modality}_specificity"] = match - float(np.nanmean(others))
                rows.append(row)
        except Exception as exc:
            failures.append({"archive": str(archive), "error": repr(exc)})
        if number % 20 == 0:
            print(f"Processed {number}/{len(archives)} archives", flush=True)

    metrics = pd.DataFrame(rows)
    metrics.to_csv(a.output_dir / "target_metrics_long.tsv", sep="\t", index=False)
    pheno = read_pheno(a.phenotypes)
    analysis = metrics.merge(pheno, on="id_event", how="left", validate="many_to_one")
    analysis["time_years"] = pd.to_numeric(analysis["days_from_V1"], errors="coerce") / 365.25
    analysis.to_csv(a.output_dir / "analysis_table_long.tsv", sep="\t", index=False)

    session_qc = analysis.groupby(["subject", "visit", "id_event"], as_index=False).agg(
        phenotype_matched=("age_open", lambda x: bool(x.notna().any())),
        idp_complete=("cbf_pvcorr", lambda x: bool(x.notna().all())),
    )
    session_qc.to_csv(a.output_dir / "session_qc.tsv", sep="\t", index=False)
    summary = {
        "archives_found": len(archives),
        "archives_processed": int(metrics["id_event"].nunique()) if not metrics.empty else 0,
        "missing_modality_records": len(failures),
        "failures": failures,
        "subjects": int(metrics["subject"].nunique()) if not metrics.empty else 0,
        "sessions": int(metrics["id_event"].nunique()) if not metrics.empty else 0,
        "target_definitions": {
            t: {"mask": f, "matching_network": n} for t, (f, n) in TARGETS.items()
        },
        "notes": [
            "Functional connectivity uses released full covariance (cv), not correlation.",
            "CARIT amplitude is time-series amplitude, not a task GLM contrast.",
            "ASL metrics are partial-volume-corrected parcel IDPs.",
            "Target weights are independent Assem task-unique vertex masks projected to AABC parcels.",
        ],
    }
    (a.output_dir / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
