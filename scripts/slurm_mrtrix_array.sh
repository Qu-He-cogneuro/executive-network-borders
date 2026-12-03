#!/usr/bin/env bash
#SBATCH --job-name=aabc_dwi
#SBATCH --partition=paul
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=logs/aabc_dwi_%A_%a.out
#SBATCH --error=logs/aabc_dwi_%A_%a.err
set -euo pipefail

: "${DWI_MANIFEST:?Export DWI_MANIFEST before sbatch}"
: "${DWI_OUTPUT_ROOT:?Export DWI_OUTPUT_ROOT before sbatch}"
: "${SLURM_ARRAY_TASK_ID:?Submit this script as an array}"

project_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
mkdir -p "$project_root/logs"

module purge
runner=()
if module spider MRtrix3 >/dev/null 2>&1; then
  module load MRtrix3
elif [[ -n "${MRTRIX_CONTAINER:-}" && -f "$MRTRIX_CONTAINER" ]]; then
  runner=(apptainer exec "$MRTRIX_CONTAINER")
else
  echo "MRtrix3 module not found. Set MRTRIX_CONTAINER to an MRtrix .sif image." >&2
  exit 1
fi

"${runner[@]}" "$project_root/scripts/run_mrtrix_connectome.sh" \
  --manifest "$DWI_MANIFEST" \
  --row "$SLURM_ARRAY_TASK_ID" \
  --output-root "$DWI_OUTPUT_ROOT" \
  --threads "${SLURM_CPUS_PER_TASK:-8}" \
  --streamlines "${DWI_STREAMLINES:-10000000}"
