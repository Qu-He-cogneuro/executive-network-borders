#!/usr/bin/env python3
"""Estimate full cortical HCP-YA cognitive-demand contrast maps.

Produces a compact NPZ array (run x 59,412 cortical grayordinates) for spatial
peakness, null-target, and split-run individualization analyses.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import warnings
import zipfile
from pathlib import Path

import nibabel as nib
import numpy as np

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_hcp30_multitask_validation import TASKS, build_design
from run_carit_refined_vertex_glm import read_events


def cli():
    p = argparse.ArgumentParser()
    p.add_argument("--hcp-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--tr", type=float, default=0.72)
    p.add_argument("--highpass-seconds", type=float, default=200.0)
    p.add_argument("--n-cortical", type=int, default=59412)
    return p.parse_args()


def main():
    a = cli()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    maps, subjects, tasks, runs, mean_rms = [], [], [], [], []
    failures = []
    archives = sorted(a.hcp_dir.glob("*_Task3TRecommended.zip"))
    for archive in archives:
        subject = re.match(r"(\d+)_", archive.name).group(1)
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
                            image = nib.Cifti2Image.from_bytes(zf.read(dtname))
                        y = np.asarray(image.dataobj[:, : a.n_cortical], dtype=np.float32).astype(
                            float
                        )
                        events = {}
                        for condition in spec["conditions"]:
                            evname = f"{base}/EVs/{condition}.txt"
                            events[condition] = (
                                read_events(zf.read(evname))
                                if evname in names
                                else np.empty((0, 3))
                            )
                        motion = np.loadtxt(
                            io.StringIO(zf.read(f"{base}/Movement_Regressors.txt").decode())
                        )
                        x, contrast, _ = build_design(
                            events, motion, y.shape[0], a.tr, a.highpass_seconds, spec["weights"]
                        )
                        cope = contrast @ (np.linalg.pinv(x) @ y)
                        maps.append(np.asarray(cope / 100.0, np.float32))
                        subjects.append(subject)
                        tasks.append(task)
                        runs.append(run)
                        mean_rms.append(
                            float(
                                np.loadtxt(
                                    io.StringIO(
                                        zf.read(f"{base}/Movement_RelativeRMS_mean.txt").decode()
                                    )
                                )
                            )
                        )
                        del image, y
        except Exception as exc:
            failures.append({"archive": str(archive), "error": repr(exc)})
        print(f"Completed cortical maps {subject}", flush=True)
    np.savez_compressed(
        a.output_dir / "hcp30_cortical_contrasts.npz",
        psc=np.stack(maps),
        subject=np.asarray(subjects),
        task=np.asarray(tasks),
        run=np.asarray(runs),
        mean_relative_rms=np.asarray(mean_rms),
        tr_seconds=np.asarray(a.tr),
        n_cortical=np.asarray(a.n_cortical),
    )
    summary = {
        "subjects": len(set(subjects)),
        "maps": len(maps),
        "shape": [len(maps), a.n_cortical],
        "failures": failures,
        "tr_seconds": a.tr,
    }
    (a.output_dir / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
