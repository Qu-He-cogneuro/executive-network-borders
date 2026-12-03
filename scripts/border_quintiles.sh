#!/usr/bin/env bash
set -euo pipefail

usage() { echo "Usage: $0 --manifest surfaces.tsv --labels MMP.dlabel.nii --output-dir DIR"; }
manifest= labels= outdir=
while (($#)); do
  case "$1" in
    --manifest) manifest=$2; shift 2 ;;
    --labels) labels=$2; shift 2 ;;
    --output-dir) outdir=$2; shift 2 ;;
    *) usage >&2; exit 2 ;;
  esac
done
[[ -f "$manifest" && -f "$labels" && -n "$outdir" ]] || { usage >&2; exit 2; }
command -v wb_command >/dev/null || { echo "wb_command is required" >&2; exit 1; }
mkdir -p "$outdir"

# Workbench creates parcel-boundary vertices directly from the label topology,
# then computes all surface distances with only border vertices retained in one
# CIFTI dimension. Python takes the minimum over border seeds.
echo -e "subject\themisphere\tlabels_metric\tdistance_metric" > "$outdir/metrics.tsv"
tail -n +2 "$manifest" | while IFS=$'\t' read -r subject hemi surface area; do
  [[ "$hemi" == L || "$hemi" == R ]] || { echo "Invalid hemisphere: $hemi" >&2; exit 1; }
  for path in "$surface" "$area"; do [[ -f "$path" ]] || { echo "Missing: $path" >&2; exit 1; }; done
  prefix="$outdir/${subject}.${hemi}"
  wb_command -cifti-separate "$labels" COLUMN \
    -label CORTEX_"$([[ "$hemi" == L ]] && echo LEFT || echo RIGHT)" "${prefix}.labels.label.gii"
  wb_command -label-to-border "$surface" "${prefix}.labels.label.gii" "${prefix}.borders.border"
  wb_command -border-to-vertices "$surface" "${prefix}.borders.border" "${prefix}.border.roi.func.gii"
  wb_command -surface-geodesic-distance-all-to-all "$surface" \
    "${prefix}.border-distance.dconn.nii" \
    -roi "${prefix}.border.roi.func.gii" -col-only -corrected-areas "$area"
  echo -e "${subject}\t${hemi}\t${prefix}.labels.label.gii\t${prefix}.border-distance.dconn.nii" \
    >> "$outdir/metrics.tsv"
done

echo "Distance matrices and $outdir/metrics.tsv created."
echo "Run: assem-hcp border-bins --manifest $outdir/metrics.tsv --output $outdir/quintiles.tsv"
