#!/usr/bin/env python3
"""Validate refined border targets using AABC cohort-wide CSV IDPs."""

from __future__ import annotations

import argparse
import csv
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

NETWORKS = ["Default", "Cingulo-Opercular", "Dorsal-attention"]
MATCH = {
    "updating": "Default",
    "inhibition": "Cingulo-Opercular",
    "switching": "Dorsal-attention",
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
]


def args():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--area-table", type=Path, required=True)
    p.add_argument("--phenotypes", type=Path, required=True)
    p.add_argument("--asl-dir", type=Path, required=True)
    p.add_argument("--full-cov-dir", type=Path, required=True)
    p.add_argument("--partial-cov-dir", type=Path, required=True)
    p.add_argument("--rest-amplitude-dir", type=Path, required=True)
    p.add_argument("--carit-amplitude-zip", type=Path, required=True)
    p.add_argument("--carit-full-cov-zip", type=Path)
    p.add_argument("--carit-partial-cov-zip", type=Path)
    p.add_argument("--output-dir", type=Path, required=True)
    return p.parse_args()


def load_csv(path_or_buffer) -> pd.DataFrame:
    data = pd.read_csv(path_or_buffer, low_memory=False)
    return data.rename(columns={data.columns[0]: "id_event"}).set_index("id_event")


def weighted_columns(data: pd.DataFrame, parcels: list[str], weights: np.ndarray):
    available = [(p, w) for p, w in zip(parcels, weights) if p in data.columns]
    if not available:
        return pd.Series(np.nan, index=data.index)
    names, values = zip(*available)
    return data.loc[:, list(names)].mul(np.asarray(values), axis=1).sum(axis=1) / sum(values)


def phenotype_table(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        headers = next(csv.reader(f))
    mapping = {h.split(" - ", 1)[0]: h for h in headers}
    data = pd.read_csv(path, usecols=[mapping[x] for x in PHENO], low_memory=False)
    return data.rename(columns={mapping[x]: x for x in PHENO})


def main():
    a = args()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    weights = pd.read_csv(a.weights, sep="\t")
    areas = pd.read_csv(a.area_table)
    with (a.full_cov_dir / "rfMRI_REST_FullCovarianceConnectivity_Default.csv").open() as f:
        covariance_header = next(csv.reader(f))[1:]
    if len(covariance_header) != len(areas):
        raise ValueError("Covariance header and area table have different parcel counts")
    areas["cov_name"] = covariance_header
    network_parcels = {
        n: areas.loc[pd.to_numeric(areas[n], errors="coerce").fillna(0) > 0, "cov_name"].tolist()
        for n in NETWORKS
    }

    target_defs = {}
    for target, group in weights.groupby("target"):
        target_defs[target] = (
            group["parcel"].astype(str).tolist(),
            group["overlap_vertices"].to_numpy(float),
        )
    tables = []

    cbf = load_csv(a.asl_dir / "PVEc_ASL_CBF.csv")
    att = load_csv(a.asl_dir / "PVEc_ASL_ATT.csv")
    for target, (parcels, w) in target_defs.items():
        tables.append(
            pd.DataFrame(
                {
                    "target": target,
                    "cbf_pvcorr": weighted_columns(cbf, parcels, w),
                    "att_pvcorr": weighted_columns(att, parcels, w),
                }
            )
        )

    full_network_data = {
        n: load_csv(a.full_cov_dir / f"rfMRI_REST_FullCovarianceConnectivity_{n}.csv")
        for n in NETWORKS
    }
    for target, (parcels, w) in target_defs.items():
        out = pd.DataFrame(index=next(iter(full_network_data.values())).index)
        out["target"] = target
        for network, data in full_network_data.items():
            out[f"rest_full_to_{network}"] = weighted_columns(data, parcels, w)
        match = MATCH[target]
        out["rest_full_specificity"] = out[f"rest_full_to_{match}"] - out[
            [f"rest_full_to_{n}" for n in NETWORKS if n != match]
        ].mean(axis=1)
        tables.append(out)

    for target, (parcels, w) in target_defs.items():
        out = None
        for source, source_weight in zip(parcels, w):
            path = a.partial_cov_dir / f"rfMRI_REST_PartialCovarianceConnectivity_{source}.csv"
            data = load_csv(path)
            source_out = pd.DataFrame(index=data.index)
            for network in NETWORKS:
                destinations = [p for p in network_parcels[network] if p != source]
                source_out[f"rest_partial_to_{network}"] = data[
                    [p for p in destinations if p in data.columns]
                ].mean(axis=1)
            if out is None:
                out = source_out * source_weight
            else:
                out = out.add(source_out * source_weight, fill_value=0)
        out = out / w.sum()
        out["target"] = target
        match = MATCH[target]
        out["rest_partial_specificity"] = out[f"rest_partial_to_{match}"] - out[
            [f"rest_partial_to_{n}" for n in NETWORKS if n != match]
        ].mean(axis=1)
        tables.append(out)

    rest_amp = load_csv(a.rest_amplitude_dir / "rfMRI_REST_FullAmplitudes.csv")
    rest_pamp = load_csv(a.rest_amplitude_dir / "rfMRI_REST_PartialAmplitudes.csv")
    with zipfile.ZipFile(a.carit_amplitude_zip) as zf:
        carit_amp = load_csv(io.BytesIO(zf.read("tfMRI_CARIT_PA_FullAmplitudes.csv")))
    for target, (parcels, w) in target_defs.items():
        tables.append(
            pd.DataFrame(
                {
                    "target": target,
                    "rest_amplitude": weighted_columns(rest_amp, parcels, w),
                    "rest_partial_amplitude": weighted_columns(rest_pamp, parcels, w),
                    "carit_amplitude": weighted_columns(carit_amp, parcels, w),
                }
            )
        )

    # Optional task-state covariance products. These are read selectively from
    # the ZIPs, so the 1.6-GB full-covariance archive need not be extracted.
    if a.carit_full_cov_zip:
        with zipfile.ZipFile(a.carit_full_cov_zip) as zf:
            carit_full_network_data = {
                n: load_csv(
                    io.BytesIO(zf.read(f"tfMRI_CARIT_PA_FullCovarianceConnectivity_{n}.csv"))
                )
                for n in NETWORKS
            }
        for target, (parcels, w) in target_defs.items():
            out = pd.DataFrame(index=next(iter(carit_full_network_data.values())).index)
            out["target"] = target
            for network, data in carit_full_network_data.items():
                out[f"carit_full_to_{network}"] = weighted_columns(data, parcels, w)
            match = MATCH[target]
            out["carit_full_specificity"] = out[f"carit_full_to_{match}"] - out[
                [f"carit_full_to_{n}" for n in NETWORKS if n != match]
            ].mean(axis=1)
            tables.append(out)

    if a.carit_partial_cov_zip:
        with zipfile.ZipFile(a.carit_partial_cov_zip) as zf:
            for target, (parcels, w) in target_defs.items():
                out = None
                for source, source_weight in zip(parcels, w):
                    member = f"tfMRI_CARIT_PA_PartialCovarianceConnectivity_{source}.csv"
                    data = load_csv(io.BytesIO(zf.read(member)))
                    source_out = pd.DataFrame(index=data.index)
                    for network in NETWORKS:
                        destinations = [p for p in network_parcels[network] if p != source]
                        available = [p for p in destinations if p in data.columns]
                        source_out[f"carit_partial_to_{network}"] = data[available].mean(axis=1)
                    out = (
                        source_out * source_weight
                        if out is None
                        else out.add(source_out * source_weight, fill_value=0)
                    )
                out = out / w.sum()
                out["target"] = target
                match = MATCH[target]
                out["carit_partial_specificity"] = out[f"carit_partial_to_{match}"] - out[
                    [f"carit_partial_to_{n}" for n in NETWORKS if n != match]
                ].mean(axis=1)
                tables.append(out)

    # Combine the modality-specific frames by event and target.
    stacked = pd.concat([table.reset_index() for table in tables], ignore_index=True)
    long = stacked.groupby(["id_event", "target"], as_index=False).first()
    long = long.merge(
        phenotype_table(a.phenotypes), on="id_event", how="left", validate="many_to_one"
    )
    long["time_years"] = pd.to_numeric(long["days_from_V1"], errors="coerce") / 365.25
    long.to_csv(a.output_dir / "fullcohort_refined_metrics.tsv", sep="\t", index=False)
    summary = {
        "subjects": int(long["id"].nunique()),
        "sessions": int(long["id_event"].nunique()),
        "rows": int(len(long)),
        "targets": list(target_defs),
        "source": "AABC cohort-wide parcel IDP CSV products",
        "notes": [
            "Full covariance represents shared plus unique covariance.",
            "Partial covariance estimates unique pairwise covariance conditional on other parcels.",
            "CARIT covariance metrics quantify task-state coupling, when optional archives are supplied.",
            "Refined surface ROIs are represented by vertex-count-weighted HCP-MMP parcels.",
        ],
    }
    (a.output_dir / "fullcohort_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
