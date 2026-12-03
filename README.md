# Executive-function border targets in HCP and AABC fMRI

Executive functions are often mapped to fixed cortical "border" targets where the multiple-demand network meets other networks ([Assem et al., 2024](https://doi.org/10.1093/cercor/bhad537)). This repository tests whether those published targets behave as stable, function-specific locations across tasks, people and sessions, using public Human Connectome Project data. It contains a command-line package for CIFTI task and resting-state analysis, plus the analysis scripts behind the results.

## Main findings

**HCP Young Adult, 30 unrelated participants** ([docs/hcp30_task_validation.md](docs/hcp30_task_validation.md))

- All three targets responded to working-memory and language demand (FDR-significant), but the expected one-target/one-function mapping did not transfer. The updating target responded *less* than the inhibition and switching targets during 2-back vs 0-back (−0.122% signal, q = 0.002).
- Responses fell off with geodesic distance from each target, but no target was more peak-like than 500 size-matched random multiple-demand locations.
- Cross-validated individualization (select in one run, test in the other) raised held-out activation in all nine target-by-task tests, yet the selected vertices overlapped only modestly between runs (Jaccard 0.14–0.39).

**AABC longitudinal resting state, 30 participants, up to 4 visits** ([docs/aabc30_rest_gradients.md](docs/aabc30_rest_gradients.md))

- Connectivity profiles of each target identified the same person at another visit with 93–98% accuracy, but the prespecified network mapping held clearly only for switching (dorsal attention network).

Together: connectivity signatures are individually stable, while local activation peaks and one-to-one function maps are not.

Methods and further results: [target definition](docs/refined_borders.md), [HCP task validation](docs/hcp30_task_validation.md), [AABC resting-state fingerprints and gradients](docs/aabc30_rest_gradients.md), and [behaviour, structure and function in the full AABC cohort](docs/aabc_multimodal.md).

## Command-line package

`pip install -e .` installs `assem-hcp`, which writes a provenance record beside every output.

| Command | Purpose |
|---|---|
| `inventory`, `find-copes`, `extract-map`, `scene-files` | Discover and validate released inputs |
| `psc`, `group-mean`, `parcellate`, `rgb` | Percent signal change, group maps, HCP-MMP1 parcel means, three-contrast RGB maps |
| `roi-summary`, `roi-contrast`, `gradient-project` | ROI summaries, specificity contrasts, projection onto connectivity gradients |
| `connectivity`, `residual-connectivity`, `edge-score` | Parcel resting and task-residual connectivity without dense 59k × 59k matrices |
| `border-bins`, `populate-simulation` | Border-distance quintiles and smoothing simulations |
| `behavior-assoc`, `longitudinal-model`, `structural-communication` | Bootstrap brain–behaviour associations, mixed-effects longitudinal models, shortest-path and navigation efficiency |

```bash
assem-hcp psc --manifest config/cope_manifest.tsv --output-dir results/psc
assem-hcp group-mean --manifest results/psc/manifest.tsv --output-dir results/group
assem-hcp parcellate --manifest results/psc/manifest.tsv \
  --labels resources/MMP1.0.32k_fs_LR.dlabel.nii --output results/mmp1_area_means.tsv
assem-hcp connectivity --manifest config/rest_manifest.tsv \
  --labels resources/MMP1.0.32k_fs_LR.dlabel.nii --output-dir results/connectivity
```

Example manifests are in `config/*.example.tsv`. Copy `config/pilot.env.example` to `config/pilot.env` and set the archive directories before running `scripts/prepare_archives.sh`, which verifies checksums and rejects path traversal during extraction.

## Analysis scripts

| Script group | Content |
|---|---|
| `run_hcp30_*`, `analyze_hcp30_*`, `run_hcp11_splitrun_pilot.py` | HCP task GLMs (TR = 0.72 s set explicitly), cross-task validation, border peakness with spatial nulls, split-run individualization, MVPA decoding |
| `analyze_aabc30_*`, `model_aabc*`, `analyze_aabc_*` | AABC resting fingerprints, gradients, longitudinal and full-cohort models |
| `derive_refined_border_masks.py`, `border_quintiles.sh`, `simulate_and_smooth.sh` | Target definition from the Assem resources; surface operations with Connectome Workbench |
| `run_hcp_v4_task.sh`, `run_mrtrix_connectome.sh`, `slurm_mrtrix_array.sh` | Wrappers for HCP Pipelines v4.0.0, MRtrix3 structural connectomes and SLURM job arrays |
| `clustered_ols_sensitivity.py`, `check_results.py` | Cluster-robust sensitivity analyses; consistency checks of the result tables |

## Requirements and data

- Python ≥ 3.11 with the dependencies in `pyproject.toml`; `pytest` runs the package tests.
- Connectome Workbench for surface operations; FSL and HCP Pipelines v4.0.0 (Linux) for GLM reruns.
- Data are not redistributed. HCP-YA and AABC data are available from the [Human Connectome Project](https://www.humanconnectome.org/) under their data use terms; the HCP-MMP1.0 labels and Assem et al. resources come from BALSA and the authors' release.

## Limitations

- The public cohorts do not contain the original three-task battery, so this is a conceptual extension, not an exact replication. The code refuses to label surrogate contrasts as `nback`, `switch` and `stop` unless `--allow-surrogate-labels` is given.
- Results of the AABC CARIT task scripts are not reported, because the repetition time of those runs could not be confirmed from the release.
- The local GLM gives transparent point estimates; it is not a byte-for-byte replacement for FSL FILM surface prewhitening.

## Licence

MIT (see `LICENSE`).
