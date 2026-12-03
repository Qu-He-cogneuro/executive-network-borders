# HCP-YA: task validation of the refined border targets (30 participants)

## Data and GLM

Thirty unrelated participants from HCP-YA 2025 contributed the recommended
3T task-fMRI packages. Each package contained MSMAll-aligned dense CIFTI time
series, LR and RL phase-encoding runs, event files, motion regressors, and
run-level performance statistics.

Some repackaged CIFTI series axes report a generic 1.0-s step, so the
documented HCP-YA 3T task TR of 0.72 s is set explicitly. With the header value
of 1.0 s, event timing is wrong: cognitive-demand contrasts turn negative and
LR and RL runs disagree. With TR = 0.72 s, all refined targets show positive
2-back minus 0-back responses, and the core-MD positive control responds
positively to all three cognitive-demand contrasts.

The local GLM used canonical double-gamma regressors and temporal derivatives,
12 motion regressors, and 200-s DCT high-pass terms. Run-wise OLS estimates
were converted using the HCP convention `cope/100`. Scaling by each vertex's
measured temporal mean produced almost identical ordering (r=0.995–0.998).
These are transparent point estimates rather than a byte-for-byte replacement
for FSL FILM surface prewhitening. Group inference used participants, not runs,
as the independent unit.

## Cross-task recruitment and specificity

The three contrasts matched Assem et al. (2020):

- working memory: 2-back minus 0-back;
- relational reasoning: relational minus match;
- language: mathematics minus story.

All targets showed FDR-significant positive WM and language responses.
Relational responses were smaller: inhibition and switching were positive,
while updating was not different from zero.

The expected updating preference did not transfer to HCP working memory.
Instead, the updating target responded less than the mean of inhibition and
switching targets (difference=-0.122% signal, q=0.00231). For relational
reasoning, updating was likewise relatively lower (q=0.0282). No target
specificity was detected for language. The masks therefore transfer as
cognitive-demand interfaces, but their task-specific ranking depends on the
paradigm and is not a fixed one-target/one-facet map.

The language means were 0.705% for updating, 0.715% for inhibition, and 0.707%
for switching. The masks contain 35, 59, and 72 non-overlapping vertices,
respectively, and no target pair produced identical participant-level
estimates. The figure reports three decimals and participant-level confidence
intervals, because the means are indistinguishable at two decimals.

## Performance associations

Task accuracy and activation were averaged across LR/RL runs before inference,
so participants rather than runs were the independent observations.
Associations were adjusted for participant-mean relative RMS. None of nine
target-by-task associations survived FDR. The smallest uncorrected result was
between inhibition-target WM response and 2-back accuracy
(partial r=0.329, p=0.0755, q=0.409). This is exploratory and not evidence of
behaviorally effective recruitment.

## Border peakness

For each hemisphere, geodesic distance from the exact mask was calculated on
the HCP group midthickness surface. Responses were summarized in the exact
mask, additional vertices within 5 mm, a 5–10-mm ring, and a 10–15-mm ring.
Subject-level peakness was exact-mask response minus the mean of the two outer
rings.

Parametric participant-level tests showed positive peakness for every WM and
language target after FDR. Relational peakness was null. However, none of the
nine effects survived the stricter spatial-null analysis. That null sampled
500 random core-MD centers per target and matched hemisphere-specific central
and surrounding vertex counts. The smallest spatial-null p was 0.0299 for
switching during WM, but q=0.269.

Thus the data show local outward gradients, but do not establish that these
published locations are more peak-like than arbitrary, size-matched core-MD
locations.

## Cross-validated individualization

Within each target's bilateral 10-mm neighborhood, the top `n` vertices were
selected in LR, where `n` matched the fixed mask's hemisphere-specific vertex
count, and evaluated only in RL. The procedure was reversed and averaged.

Individualization improved held-out activation for all nine target-by-task
tests after FDR:

- WM gain: 0.134–0.169% signal;
- relational gain: 0.066–0.101%;
- language gain: 0.319–0.400%.

LR/RL selected-set Jaccard overlap was modest:

- WM: 0.250–0.273;
- relational: 0.138–0.169;
- language: 0.350–0.391.

The result supports functional local refinement rather than exact vertex
identity. It is relevant to TMS targeting because selection and evaluation are
independent, but it does not yet show that individualized locations improve
behavior or stimulation response.

## Task decoding

Task identity was decoded from the 166 exact border vertices using
leave-one-subject-out nearest-centroid classifiers. Permutations shuffled task
labels within participants.

- Magnitude-preserving accuracy: 77.8%, p=0.000999.
- Within-map demeaned and normalized topographic accuracy: 51.1%, p=0.003996.
- Chance: 33.3%.

The difference between the classifiers indicates that global cognitive-demand
magnitude carries much of the task information, while significant residual
topographic information remains after magnitude removal.

## Interpretation

The clearest result is the cross-validated gain from local individualization,
not a replication of the published task preference. The independently defined
border targets form a domain-general, task-informative cortical interface.
Their task-specific ranking does not generalize across paradigms, and the
published locations are not more peak-like than size-matched core-MD locations
under a spatial null. Functional refinement within 10 mm nevertheless gives
held-out activation gains, which supports individualized local target selection
for neuromodulation.

## Outputs

- `outputs/hcp30_multitask_validation/figure_hcp_multitask_validation.png`
- `outputs/hcp30_border_peakness/figure_hcp_border_peakness_individualization.png`
- `outputs/hcp30_task_decoding/figure_hcp_task_decoding.png`
- `outputs/hcp30_multitask_validation/hcp_multitask_group_tests.tsv`
- `outputs/hcp30_multitask_validation/hcp_multitask_behavior_tests.tsv`
- `outputs/hcp30_border_peakness/peakness_tests.tsv`
- `outputs/hcp30_border_peakness/individualization_tests.tsv`
- `outputs/hcp30_task_decoding/run_summary.json`

## Reproduction

```bash
python scripts/run_hcp30_multitask_validation.py \
  --hcp-dir "/path/to/HCP_YA_30unrelated_taskfMRI" \
  --mask-dir outputs/refined_border_masks/Results/task_shifts \
  --core-md "/path/to/Assem_et_al_resources/scenes/template_files/MD_stuff/coreMDparcels.dlabel.nii" \
  --output-dir outputs/hcp30_multitask_validation

python scripts/run_hcp30_cortical_contrasts.py \
  --hcp-dir "/path/to/HCP_YA_30unrelated_taskfMRI" \
  --output-dir outputs/hcp30_cortical_contrasts

python scripts/analyze_hcp30_border_peakness.py \
  --contrast-npz outputs/hcp30_cortical_contrasts/hcp30_cortical_contrasts.npz \
  --mask-dir outputs/refined_border_masks/Results/task_shifts \
  --core-md "/path/to/Assem_et_al_resources/scenes/template_files/MD_stuff/coreMDparcels.dlabel.nii" \
  --left-surface "/path/to/Assem_et_al_resources/scenes/template_files/Q1-Q6_Related449.L.midthickness_MSMAll_2_d41_WRN_DeDrift.32k_fs_LR.surf.gii" \
  --right-surface "/path/to/Assem_et_al_resources/scenes/template_files/Q1-Q6_Related449.R.midthickness_MSMAll_2_d41_WRN_DeDrift.32k_fs_LR.surf.gii" \
  --output-dir outputs/hcp30_border_peakness \
  --null-centers 500

python scripts/analyze_hcp30_task_decoding.py \
  --contrast-npz outputs/hcp30_cortical_contrasts/hcp30_cortical_contrasts.npz \
  --mask-dir outputs/refined_border_masks/Results/task_shifts \
  --output-dir outputs/hcp30_task_decoding \
  --permutations 1000
```
