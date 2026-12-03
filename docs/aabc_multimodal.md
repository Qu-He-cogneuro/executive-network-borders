# AABC: behaviour, structure and function of the border targets

## Dataset and models

The integrated table contains 1,390 participants, 2,789 imaging events, and
8,367 target-event rows. Refined 5-mm masks are represented in parcel IDPs by
vertex-overlap-weighted HCP-MMP parcels. Structural outcomes are thickness,
T1w/T2w myelin-sensitive contrast, surface area, and volume. Surface area and
volume models adjust for estimated intracranial volume (eTIV).

Matched behavioral outcomes are:

- updating: NIH Toolbox List Sorting Working Memory;
- inhibition: NIH Toolbox Flanker Inhibitory Control and Attention;
- switching: NIH Toolbox Dimensional Change Card Sort.

For each target and brain measure, the longitudinal model separates:

- `brain_between`: the participant's mean brain value across visits;
- `brain_within`: visit-specific deviation from that participant's mean;
- `brain_within × baseline_age`: whether within-person coupling varies by age.

Models adjust for follow-up time, baseline age, sex, study, site, and eTIV.
BH-FDR is performed across 36 target-measure models separately for each
coefficient.

## Structural aging

All three targets showed lower thickness in older participants and
within-person thinning over follow-up. Standardized longitudinal estimates per
year were:

- updating: -0.0547;
- inhibition: -0.0587;
- switching: -0.0403.

Target volume also declined longitudinally:

- updating: -0.0244;
- inhibition: -0.0456;
- switching: -0.0144.

Surface area did not show FDR-significant longitudinal change. Mean myelin-map
values did not change significantly at the mean baseline age. The inhibition
myelin age-by-time interaction was negative and FDR-significant, suggesting
steeper longitudinal change at older baseline ages. The measure is a
T1w/T2w myelin-sensitive contrast, not histological myelin; B1+, tissue water,
atrophy, and preprocessing also affect it.

## Brain-behavior models

Nine stable between-person associations survived FDR:

- larger updating-target surface area and volume predicted better List Sorting;
- larger switching-target surface area and volume predicted better DCCS;
- higher rest amplitude predicted better List Sorting and DCCS;
- higher updating-target CARIT amplitude predicted better List Sorting;
- higher switching-target CBF predicted better DCCS;
- higher inhibition-target ATT predicted better Flanker.

The ATT direction is not straightforwardly beneficial: longer arterial transit
time is usually considered less efficient perfusion, so this association may
reflect regional or vascular confounding rather than healthier target function.

No `brain_within` coefficient survived FDR. Thus the analysis does not show
that visit-to-visit brain change tracks visit-to-visit cognitive change.
The only FDR-significant age moderation was for inhibition-target rest
amplitude: the within-person brain-behavior association became more positive
with older baseline age. This is hypothesis-generating and does not by itself
establish compensation.

## Cross-modal convergence

At V1, every feature was residualized for baseline age, eTIV, sex, study, and
site. PC1 scores were then estimated separately for functional, structural, and
behavioral blocks.

Functional-behavioral convergence was absent:

- updating: r = 0.017, q = 0.620;
- inhibition: r = -0.001, q = 0.975;
- switching: r = 0.038, q = 0.230.

Functional-structural convergence was weak and target dependent:

- updating: r = 0.099, q < 0.001;
- inhibition: r = -0.042, q = 0.176;
- switching: r = -0.068, q = 0.027.

Structural-behavioral convergence was modest for updating and switching:

- updating: r = 0.192, q < 0.001;
- inhibition: r = 0.054, q = 0.091;
- switching: r = 0.184, q < 0.001.

Structural PC1 was dominated by surface area and volume. Even after eTIV
adjustment, this should be interpreted as local cortical size, not a general
"structural health" factor. The sign of a functional PC depends on its
orientation; the loadings table gives the direction.

Convergence is therefore partial. The refined targets showed coherent
functional organization and consistent structural aging, but functional,
structural, and behavioral measures did not fall on a single common axis after
demographic and scanner adjustment.

## Exact-vertex CARIT performance

For 112 QC-passing CARIT sessions from 30 participants, NoGo accuracy was
derived from correct-rejection and false-alarm EV counts. Higher mean
inhibition activation and higher inhibition specificity were associated with
poorer mean NoGo performance before multiple-comparison correction. Neither
association survived correction across eight coefficients:

- inhibition activation between-person: p = 0.0139, q = 0.111;
- inhibition specificity between-person: p = 0.0334, q = 0.134.

No within-person activation-performance association was detected, and neither
activation measure predicted NIH Flanker performance. The direction is more
consistent with inefficiency, task difficulty, or reactive recruitment than
successful compensation, but the corrected evidence is insufficient for that
claim.
