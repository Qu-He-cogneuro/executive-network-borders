# Definition of the refined border targets

## Independent target definition

Targets are defined entirely from Assem resources, before examining AABC
outcomes. For each EF facet and hemisphere:

1. core-MD boundary vertices are identified from
   `coreMD_borders_vertices.dscalar.nii`;
2. the surface mesh is used to retain boundary vertices immediately adjacent
   to the hypothesised specialized network (updating–DMN,
   inhibition–cingulo-opercular, switching–dorsal-attention);
3. candidates are scored by the product of cross-subject top-5% activation
   overlap and positive task-versus-other-task selectivity;
4. the highest-scoring vertex seeds a 5 mm geodesic disk restricted to core MD;
5. left and right disks are combined for the primary bilateral ROI.

This produced 35 updating, 59 inhibition, and 72 switching vertices, each
mapping to two HCP-MMP parcels.

## Validation hierarchy

- Spatial/pilot layer: the 30 downloaded subjects and their dense or
  subject-level IDP packages.
- Powered validation layer: cohort-wide AABC CSV IDPs, providing 1,390
  participants and 2,789 visits.
- Primary target: inhibition border.
- Updating and switching remain exploratory.
- Mixed model:
  `z(outcome) ~ time × baseline_age + sex + study + site + (1|subject)`.
- FDR is controlled across 24 target/outcome tests separately for baseline age,
  time, and the interaction.

## Main full-cohort inhibition results

Longitudinal effects surviving FDR:

- resting-state full amplitude decreased;
- arterial transit time increased;
- partial-covariance specificity for the cingulo-opercular network decreased.

Baseline age was additionally associated with lower CARIT/rest amplitudes,
lower CBF, higher ATT, and weaker partial-covariance coupling/specificity.
These are imaging-marker associations, not evidence of TMS efficacy.

## Dense preprocessed data versus CSV covariance/IDP products

The cohort-wide products are preferable for powered tests of predefined,
parcel-level static outcomes. They are small, standardized, already denoised,
and cover nearly the full release.

Dense preprocessed time series are required for:

- vertex-level localization within an HCP-MMP parcel;
- CARIT event-related GLMs such as NoGo > Go;
- time-resolved or state-specific connectivity;
- subject-specific gradients, borders, and individualized targets;
- alternative nuisance regression, filtering, or connectivity estimators;
- trial-level behavior–brain models.

The CSV covariance matrices cannot recover temporal ordering, task conditions,
vertex-level peaks, or preprocessing choices made during their creation. The
analyses therefore combine full-cohort tests on the CSV products with spatial
and task analyses of dense data in the 30-participant sample.

## Commands

See the source scripts:

- `scripts/derive_refined_border_masks.py`
- `scripts/analyze_aabc30_archive_native.py`
- `scripts/analyze_aabc_fullcohort_csv.py`
- `scripts/model_aabc_fullcohort_refined.py`
