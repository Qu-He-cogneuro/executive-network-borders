#!/usr/bin/env python3
"""Derive independent, compact EF border-peak masks from Assem resources.

For each task and hemisphere:
1. identify core-MD border vertices adjacent on the surface mesh to the
   hypothesised specialized network;
2. choose the vertex with maximal cross-subject top-5% activation overlap;
3. break ties with the continuous task-versus-other-tasks selectivity map;
4. form a 5 mm geodesic disk, restricted to core MD.

The two hemispheric disks are combined into one bilateral mask per EF facet.
"""

from __future__ import annotations

import argparse
import heapq
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from nibabel.cifti2 import cifti2_axes

TARGETS = {
    "updating": ("nb", "DMN", "Default"),
    "inhibition": ("ss", "CON", "Cingulo-Opercular"),
    "switching": ("ts", "DAN", "Dorsal-attention"),
}
STRUCTURES = {
    "L": "CIFTI_STRUCTURE_CORTEX_LEFT",
    "R": "CIFTI_STRUCTURE_CORTEX_RIGHT",
}


def args():
    p = argparse.ArgumentParser()
    p.add_argument("--assem-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--radius-mm", type=float, default=5.0)
    return p.parse_args()


def dense_to_full(path: Path, fill=0.0):
    img = nib.load(path)
    data = np.asarray(img.dataobj)[0]
    axis = img.header.get_axis(1)
    out = {}
    for structure, slc, subaxis in axis.iter_structures():
        if "CORTEX" in structure:
            values = np.full(axis.nvertices[structure], fill, dtype=float)
            values[subaxis.vertex] = data[slc]
            out[structure] = values
    return out, img


def parcel_label_to_full(path: Path, label_name: str):
    img = nib.load(path)
    values = np.asarray(img.dataobj)[0]
    parcels = img.header.get_axis(1)
    labels = img.header.get_axis(0).label[0]
    code = next(k for k, v in labels.items() if v[0] == label_name)
    out = {s: np.zeros(n, dtype=bool) for s, n in parcels.nvertices.items()}
    for i, parcel in enumerate(parcels.vertices):
        if values[i] != code:
            continue
        for structure, vertices in parcel.items():
            out[structure][vertices] = True
    return out


def parcel_lookup(path: Path):
    img = nib.load(path)
    parcels = img.header.get_axis(1)
    out = {s: np.full(n, "", dtype=object) for s, n in parcels.nvertices.items()}
    for i, parcel in enumerate(parcels.vertices):
        for structure, vertices in parcel.items():
            out[structure][vertices] = str(parcels.name[i])
    return out


def adjacency_and_lengths(coords: np.ndarray, triangles: np.ndarray):
    adjacency = [dict() for _ in range(len(coords))]
    for triangle in triangles:
        a, b, c = map(int, triangle)
        for u, v in ((a, b), (a, c), (b, c)):
            distance = float(np.linalg.norm(coords[u] - coords[v]))
            adjacency[u][v] = min(distance, adjacency[u].get(v, np.inf))
            adjacency[v][u] = min(distance, adjacency[v].get(u, np.inf))
    return adjacency


def geodesic_disk(seed: int, adjacency, radius: float, allowed: np.ndarray):
    distance = {seed: 0.0}
    queue = [(0.0, seed)]
    while queue:
        d, vertex = heapq.heappop(queue)
        if d != distance[vertex] or d > radius:
            continue
        for neighbor, length in adjacency[vertex].items():
            if not allowed[neighbor]:
                continue
            candidate = d + length
            if candidate <= radius and candidate < distance.get(neighbor, np.inf):
                distance[neighbor] = candidate
                heapq.heappush(queue, (candidate, neighbor))
    return np.asarray(sorted(distance), dtype=int)


def full_to_dense(full, brain_axis):
    data = np.zeros(brain_axis.size, dtype=np.float32)
    for structure, slc, subaxis in brain_axis.iter_structures():
        if structure in full:
            data[slc] = full[structure][subaxis.vertex]
    return data


def main():
    a = args()
    root = a.assem_dir
    templates = root / "scenes" / "template_files"
    out_masks = a.output_dir / "Results" / "task_shifts"
    out_masks.mkdir(parents=True, exist_ok=True)

    core, _ = dense_to_full(templates / "MD_stuff" / "coreMDparcels.dlabel.nii")
    border, reference = dense_to_full(templates / "borders" / "coreMD_borders_vertices.dscalar.nii")
    brain_axis = reference.header.get_axis(1)
    lookup = parcel_lookup(templates / "CAB-NP" / "CAB-NP_V210version_CON.plabel.nii")
    networks = {
        target: parcel_label_to_full(
            templates / "CAB-NP" / f"CAB-NP_V210version_{short}.plabel.nii",
            network,
        )
        for target, (_, short, network) in TARGETS.items()
    }
    overlap = {
        target: dense_to_full(
            root / "Results" / "borders_simulation" / f"real_{task}_top95_subjoverlap.dscalar.nii"
        )[0]
        for target, (task, _, _) in TARGETS.items()
    }
    selectivity = {
        target: dense_to_full(
            root
            / "mri_data"
            / "group_avg_results"
            / "allsubjs_merged"
            / f"all_subjs_visual_{'nbk' if task == 'nb' else task}"
            "_HvsE_vs_others_coreMDonly_psc.dscalar.nii"
        )[0]
        for target, (task, _, _) in TARGETS.items()
    }

    surface_dir = (
        root
        / "HCP_MD"
        / "CognitiveDemandContrasts"
        / "Q1-Q6_Related449"
        / "Q1-Q6_Related449"
        / "MNINonLinear"
        / "fsaverage_LR32k"
    )
    surfaces = {}
    for hemi in STRUCTURES:
        surface = nib.load(
            surface_dir / f"Q1-Q6_Related449.{hemi}.midthickness_MSMAll_2_d41_WRN_DeDrift"
            ".32k_fs_LR.surf.gii"
        )
        coords = np.asarray(surface.darrays[0].data)
        triangles = np.asarray(surface.darrays[1].data)
        surfaces[hemi] = (coords, adjacency_and_lengths(coords, triangles))

    metadata = []
    masks = {
        target: {
            structure: np.zeros(n, dtype=float) for structure, n in brain_axis.nvertices.items()
        }
        for target in TARGETS
    }
    for target, (task, _, network) in TARGETS.items():
        for hemi, structure in STRUCTURES.items():
            coords, adjacency = surfaces[hemi]
            candidates = []
            for vertex in np.flatnonzero((border[structure] > 0) & (core[structure] > 0)):
                if any(networks[target][structure][n] for n in adjacency[vertex]):
                    candidates.append(int(vertex))
            candidates = np.asarray(candidates, dtype=int)
            if not len(candidates):
                raise RuntimeError(f"No interface candidates for {target} {hemi}")
            reproducibility = overlap[target][structure][candidates] / 100.0
            specificity = np.clip(selectivity[target][structure][candidates], 0.0, None)
            peak_score = reproducibility * specificity
            seed = int(candidates[np.nanargmax(peak_score)])
            disk = geodesic_disk(seed, adjacency, a.radius_mm, allowed=core[structure] > 0)
            masks[target][structure][disk] = 1.0
            metadata.append(
                {
                    "target": target,
                    "task_code": task,
                    "network": network,
                    "hemisphere": hemi,
                    "seed_vertex_32k": seed,
                    "seed_x": float(coords[seed, 0]),
                    "seed_y": float(coords[seed, 1]),
                    "seed_z": float(coords[seed, 2]),
                    "seed_parcel": lookup[structure][seed],
                    "interface_vertices": int(len(candidates)),
                    "subject_top5_overlap_percent": float(overlap[target][structure][seed]),
                    "task_selectivity_psc": float(selectivity[target][structure][seed]),
                    "peak_score": float(
                        overlap[target][structure][seed]
                        / 100.0
                        * max(selectivity[target][structure][seed], 0.0)
                    ),
                    "geodesic_radius_mm": a.radius_mm,
                    "roi_vertices": int(len(disk)),
                }
            )

        scalar = cifti2_axes.ScalarAxis([target])
        data = full_to_dense(masks[target], brain_axis)[None, :]
        image = nib.Cifti2Image(
            data, header=nib.cifti2.Cifti2Header.from_axes((scalar, brain_axis))
        )
        filename = f"unique_{task}_sigvertx_p0.05FDR.dscalar.nii"
        nib.save(image, out_masks / filename)

    pd.DataFrame(metadata).to_csv(
        a.output_dir / "refined_border_seed_metadata.tsv", sep="\t", index=False
    )
    summary = {
        "definition": "bilateral 5-mm geodesic disks around reproducible task peaks on predicted core-MD/network interfaces",
        "radius_mm": a.radius_mm,
        "selection_data": "Assem et al.; independent of AABC",
        "seed_score": "(top-5%-overlap proportion) × max(task-vs-other-task selectivity, 0)",
        "seeds": metadata,
    }
    (a.output_dir / "refined_border_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
