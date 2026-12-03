#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: run_hcp_v4_task.sh --study-folder DIR --subjects FILE
       --level1 RUN@RUN --level1-fsfs FSF@FSF --level2 NAME --level2-fsf NAME
       [--confound Movement_Regressors_dt.txt]

Requires HCPPIPEDIR to point to HCP Pipelines tag v4.0.0 and FSL/Workbench
environment variables to be configured.
EOF
}

study= subjects= level1= level1_fsfs= level2= level2_fsf=
confound=Movement_Regressors_dt.txt
while (($#)); do
  case "$1" in
    --study-folder) study=$2; shift 2 ;;
    --subjects) subjects=$2; shift 2 ;;
    --level1) level1=$2; shift 2 ;;
    --level1-fsfs) level1_fsfs=$2; shift 2 ;;
    --level2) level2=$2; shift 2 ;;
    --level2-fsf) level2_fsf=$2; shift 2 ;;
    --confound) confound=$2; shift 2 ;;
    *) usage >&2; exit 2 ;;
  esac
done
for value in "$study" "$subjects" "$level1" "$level1_fsfs" "$level2" "$level2_fsf"; do
  [[ -n "$value" ]] || { usage >&2; exit 2; }
done
: "${HCPPIPEDIR:?Set HCPPIPEDIR to HCP Pipelines v4.0.0}"
pipeline="$HCPPIPEDIR/TaskfMRIAnalysis/TaskfMRIAnalysis.sh"
[[ -x "$pipeline" ]] || { echo "Not executable: $pipeline" >&2; exit 1; }
version=$("$pipeline" --version 2>&1 || true)
if [[ "$version" != *"4.0.0"* ]]; then
  echo "HCPPIPEDIR does not report v4.0.0: $version" >&2
  exit 1
fi

while IFS= read -r subject; do
  [[ -n "$subject" && "$subject" != \#* ]] || continue
  results="$study/$subject/MNINonLinear/Results"
  [[ -d "$results" ]] || { echo "Missing Results directory: $results" >&2; exit 1; }
  IFS='@' read -r -a runs <<< "$level1"
  for run in "${runs[@]}"; do
    confound_path="$results/$run/$confound"
    [[ -f "$confound_path" ]] || { echo "Missing 12-column confound file: $confound_path" >&2; exit 1; }
    columns=$(awk 'NF { print NF; exit }' "$confound_path")
    [[ "$columns" == 12 ]] || {
      echo "Expected 12 columns in $confound_path, found $columns" >&2
      exit 1
    }
  done
  "$pipeline" \
    --path="$study" --subject="$subject" \
    --lvl1tasks="$level1" --lvl1fsfs="$level1_fsfs" \
    --lvl2task="$level2" --lvl2fsf="$level2_fsf" \
    --lowresmesh=32 --grayordinatesres=2 \
    --origsmoothingFWHM=2 --confound="$confound" \
    --finalsmoothingFWHM=2 --temporalfilter=200 \
    --vba=NO --regname=NONE --parcellation=NONE --parcellationfile=NONE
done < "$subjects"
