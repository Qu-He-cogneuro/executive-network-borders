#!/usr/bin/env bash
set -euo pipefail

usage() {
  echo "Usage: $0 --manifest TSV --row N --output-root DIR [--streamlines N] [--threads N]"
}

manifest=
row=
output_root=
streamlines=10000000
threads=8
while (($#)); do
  case "$1" in
    --manifest) manifest=$2; shift 2 ;;
    --row) row=$2; shift 2 ;;
    --output-root) output_root=$2; shift 2 ;;
    --streamlines) streamlines=$2; shift 2 ;;
    --threads) threads=$2; shift 2 ;;
    *) usage >&2; exit 2 ;;
  esac
done
[[ -f "$manifest" && -n "$row" && -n "$output_root" ]] || { usage >&2; exit 2; }
[[ "$row" =~ ^[1-9][0-9]*$ ]] || { echo "--row must be 1-based" >&2; exit 2; }

for command in mrconvert dwi2response dwi2fod tckgen tcksift2 tck2connectome; do
  command -v "$command" >/dev/null || { echo "Missing MRtrix command: $command" >&2; exit 1; }
done

record=$(awk -F '\t' -v target="$row" 'NR == target + 1 { print; exit }' "$manifest")
[[ -n "$record" ]] || { echo "No manifest row $row" >&2; exit 2; }
IFS=$'\t' read -r session dwi bval bvec mask response_wm response_gm response_csf \
  fod_wm fod_gm fod_csf five_tissue parcellation <<< "$record"
for path in "$dwi" "$bval" "$bvec" "$mask" "$five_tissue" "$parcellation"; do
  [[ -f "$path" ]] || { echo "Missing input: $path" >&2; exit 2; }
done

out="$output_root/$session"
mkdir -p "$out"
lock="$out/.running"
done_marker="$out/.complete"
[[ ! -e "$done_marker" ]] || { echo "Already complete: $session"; exit 0; }
if ! mkdir "$lock" 2>/dev/null; then
  echo "Another process appears to be running $session" >&2
  exit 1
fi
trap 'rmdir "$lock" 2>/dev/null || true' EXIT

dwi_mif="$out/dwi.mif"
tractogram="$out/wholebrain_${streamlines}.tck"
weights="$out/sift2_weights.txt"
connectome="$out/connectome_sift2.csv"
lengths="$out/connectome_length.csv"
assignments="$out/assignments.csv"

mrconvert "$dwi" "$dwi_mif" -fslgrad "$bvec" "$bval" -datatype float32 -force
dwi2response dhollander "$dwi_mif" "$response_wm" "$response_gm" "$response_csf" \
  -mask "$mask" -nthreads "$threads" -force
dwi2fod msmt_csd "$dwi_mif" \
  "$response_wm" "$fod_wm" "$response_gm" "$fod_gm" "$response_csf" "$fod_csf" \
  -mask "$mask" -nthreads "$threads" -force
tckgen "$fod_wm" "$tractogram" -act "$five_tissue" -backtrack -crop_at_gmwmi \
  -seed_dynamic "$fod_wm" -select "$streamlines" -maxlength 300 \
  -cutoff 0.06 -nthreads "$threads" -force
tcksift2 "$tractogram" "$fod_wm" "$weights" -act "$five_tissue" \
  -nthreads "$threads" -force
tck2connectome "$tractogram" "$parcellation" "$connectome" \
  -tck_weights_in "$weights" -symmetric -zero_diagonal \
  -out_assignments "$assignments" -nthreads "$threads" -force
tck2connectome "$tractogram" "$parcellation" "$lengths" \
  -scale_length -stat_edge mean -symmetric -zero_diagonal \
  -nthreads "$threads" -force

{
  echo "session=$session"
  echo "streamlines=$streamlines"
  echo "threads=$threads"
  echo "mrtrix_version=$(mrconvert -version 2>&1 | head -n 1)"
  date -u '+completed_utc=%Y-%m-%dT%H:%M:%SZ'
} > "$out/provenance.txt"
touch "$done_marker"
echo "Completed $session"
