#!/usr/bin/env bash
set -euo pipefail

usage() {
  echo "Usage: $0 --config FILE [--verify-only] [--hcp-regex REGEX] [--aabc-regex REGEX]"
}

config=
verify_only=0
hcp_regex='.*[.]zip$'
aabc_regex='.*[.]zip$'
while (($#)); do
  case "$1" in
    --config) config=$2; shift 2 ;;
    --verify-only) verify_only=1; shift ;;
    --hcp-regex) hcp_regex=$2; shift 2 ;;
    --aabc-regex) aabc_regex=$2; shift 2 ;;
    *) usage >&2; exit 2 ;;
  esac
done
[[ -n "$config" && -f "$config" ]] || { usage >&2; exit 2; }

# shellcheck disable=SC1090
source "$config"
: "${HCP_YA_ARCHIVES:?Set HCP_YA_ARCHIVES}"
: "${AABC_ARCHIVES:?Set AABC_ARCHIVES}"
: "${HCP_YA_OUTPUT:?Set HCP_YA_OUTPUT}"
: "${AABC_OUTPUT:?Set AABC_OUTPUT}"

verify_dir() {
  local archive_dir=$1
  local failures=0
  local count=0
  while IFS= read -r -d '' checksum; do
    count=$((count + 1))
    local archive=${checksum%.md5}
    if [[ ! -f "$archive" ]]; then
      echo "MISSING archive for $checksum" >&2
      failures=$((failures + 1))
      continue
    fi
    local expected
    expected=$(awk '{print $1}' "$checksum")
    local actual
    actual=$(md5 -q "$archive" 2>/dev/null || md5sum "$archive" | awk '{print $1}')
    if [[ "$expected" != "$actual" ]]; then
      echo "CHECKSUM FAILED: $archive" >&2
      failures=$((failures + 1))
    else
      echo "OK: $archive"
    fi
  done < <(find "$archive_dir" -maxdepth 1 -type f -name '*.zip.md5' -print0)
  ((count > 0)) || { echo "No .zip.md5 files in $archive_dir" >&2; return 1; }
  ((failures == 0))
}

safe_extract_dir() {
  local archive_dir=$1
  local output_dir=$2
  local package_regex=$3
  mkdir -p "$output_dir"
  while IFS= read -r -d '' archive; do
    if [[ ! "$(basename "$archive")" =~ $package_regex ]]; then
      continue
    fi
    if unzip -Z1 "$archive" | awk '
      /^\// || /^[A-Za-z]:\\/ || (^|\/)\.\.(\/|$)/ { bad=1 }
      END { exit bad ? 0 : 1 }
    '; then
      echo "Unsafe path in $archive; refusing extraction" >&2
      return 1
    fi
    local marker="$output_dir/.extracted-$(basename "$archive").ok"
    if [[ -e "$marker" ]]; then
      echo "SKIP already extracted: $archive"
      continue
    fi
    echo "EXTRACT: $archive"
    unzip -n "$archive" -d "$output_dir"
    touch "$marker"
  done < <(find "$archive_dir" -maxdepth 1 -type f -name '*.zip' -print0)
}

verify_dir "$HCP_YA_ARCHIVES"
verify_dir "$AABC_ARCHIVES"
if ((verify_only == 0)); then
  safe_extract_dir "$HCP_YA_ARCHIVES" "$HCP_YA_OUTPUT" "$hcp_regex"
  safe_extract_dir "$AABC_ARCHIVES" "$AABC_OUTPUT" "$aabc_regex"
fi
