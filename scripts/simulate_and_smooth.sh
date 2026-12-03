#!/usr/bin/env bash
set -euo pipefail

usage() { echo "Usage: $0 --manifest simulation.tsv --fwhm \"4 12 20\" --output-dir DIR"; }
manifest= fwhm= outdir=
while (($#)); do
  case "$1" in
    --manifest) manifest=$2; shift 2 ;;
    --fwhm) fwhm=$2; shift 2 ;;
    --output-dir) outdir=$2; shift 2 ;;
    *) usage >&2; exit 2 ;;
  esac
done
[[ -f "$manifest" && -n "$fwhm" && -n "$outdir" ]] || { usage >&2; exit 2; }
command -v wb_command >/dev/null || { echo "wb_command is required" >&2; exit 1; }
mkdir -p "$outdir"

# Manifest columns:
# subject, contrast, populated_dscalar, left_surface, right_surface
tail -n +2 "$manifest" | while IFS=$'\t' read -r subject contrast input left right; do
  for path in "$input" "$left" "$right"; do [[ -f "$path" ]] || { echo "Missing: $path" >&2; exit 1; }; done
  for width in $fwhm; do
    sigma=$(awk -v w="$width" 'BEGIN { printf "%.9g", w / sqrt(8 * log(2)) }')
    output="$outdir/${subject}.${contrast}.fwhm-${width}.dscalar.nii"
    wb_command -cifti-smoothing "$input" "$sigma" "$sigma" COLUMN "$output" \
      -left-surface "$left" -right-surface "$right"
  done
done
