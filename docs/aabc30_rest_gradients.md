# AABC: longitudinal resting-state fingerprints and gradients (30 participants)

## Available data and resolution

The 117 `ProcIDP.zip` archives cover 30 V1, 30 V2, 30 V3, and 27 V4
sessions from 30 participants. Each archive contains released 379-parcel
resting time series and connectivity matrices. The present analysis uses the
360 cortical HCP-MMP parcels and the released full covariance (`cv`) matrix.

These are parcel-level, concatenated-rest products. They support longitudinal
fingerprints and parcel gradients, but not vertex-level gradient borders or
split-run reliability.

## Fingerprint method and results

Each refined target was represented by its vertex-overlap-weighted HCP-MMP
parcels. Its complete 360-parcel covariance profile was retained, along with
mean covariance to DMN, CON, and DAN.

Visit-to-visit correlations of the full target profiles were high:

- updating: mean within-person r = 0.846 versus between-person r = 0.679;
- inhibition: 0.844 versus 0.667;
- switching: 0.843 versus 0.673.

Nearest-profile participant identification, excluding candidates from the
same visit, was:

- updating: 98.3%;
- inhibition: 94.9%;
- switching: 93.2%.

The released parcel covariance profiles therefore contain stable individual
information. It does not show that the exact cortical
location of a border is individually stable, because the group-defined masks
and parcellation are fixed.

The mean network pattern only partly supported the prespecified mapping:

- switching had strong DAN covariance and positive DAN specificity;
- updating coupled positively to DMN but more strongly to DAN; its positive
  DMN specificity was partly driven by negative CON covariance;
- inhibition did not preferentially couple to CON and had negative
  prespecified matching specificity.

Thus the results support reproducible fingerprints, especially
switching-DAN, but not a clean one-to-one mapping for all three facets.

## Gradient method

For each 360 × 360 covariance matrix:

1. retain positive connections in the top 10% of each parcel profile;
2. calculate cosine affinity between sparsified profiles;
3. calculate a diffusion embedding;
4. retain the first three non-stationary gradients;
5. align every session orthogonally to a V1 group template.

The V1 template eigenvalues for gradients 1–3 were 0.904, 0.758, and 0.642.
The refined targets were projected into this space by parcel-overlap weights.

Local transition strength is the mean gradient-space distance from each target
parcel to parcels sharing a surface-mesh boundary. This is a parcel-level
transition proxy, not an exact vertex-level border gradient.

At V1, updating and switching occupied very similar positions in gradients
1–3. The inhibition target was more displaced on gradient 2. Local transition
strength was highest for inhibition (0.0708), followed by switching (0.0693)
and updating (0.0622), but these descriptive differences have not been tested
against spatially matched null parcels.

## Longitudinal and behavioral models

Mixed models tested follow-up time, baseline age, and their interaction while
adjusting for sex, study, and site. Eighteen target-outcome models covered
network specificity, gradients 1–2, eccentricity, local transition strength,
and matched-network distance.

No longitudinal, baseline-age, or age-by-time association survived FDR.
Nominal declines in inhibition matching specificity and inhibition local
transition strength did not survive correction.

Matched-domain behavior models separated between-person from within-person
brain variation. No association survived FDR. Nominal associations between
updating eccentricity and List Sorting, and between within-person switching
network distance and DCCS, did not survive correction.

In this selected 30-person longitudinal sample, the resting connectivity
profiles of the refined targets were highly reproducible within individuals,
whereas parcel-level gradient position and transition strength showed no
FDR-corrected longitudinal or cognitive association.
