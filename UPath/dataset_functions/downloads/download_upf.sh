#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
case "${1:-}" in
  64) file_id=1cNZEP4Vo2y8-P-RTOkRI4creoEGcAW80 ;;
  128) file_id=1ZIYbifxCjqFyPxQwHgs5Aorqa3KfU4B0 ;;
  *) echo "Usage: $0 64|128 [existing-tar.zst]" >&2; exit 2 ;;
esac
size="$1"
destination="$root/datasets/$size/upf"
if [[ -d "$destination/test" ]]; then
  echo "Dataset already present at $destination/test"
  exit 0
fi
mkdir -p "$destination"
temporary="$(mktemp -d "$destination/download.XXXXXX")"
trap 'rm -rf -- "$temporary"' EXIT
archive="${2:-$temporary/dataset.tar.zst}"
if [[ $# == 1 ]]; then
  gdown "$file_id" -O "$archive"
fi
python - "$archive" "$temporary" "$size" <<'PY'
from pathlib import Path
import sys
import tarfile

import zstandard

archive_path, directory, size = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
with archive_path.open("rb") as source:
    decoder = zstandard.ZstdDecompressor(max_window_size=2**30)
    with decoder.stream_reader(source) as stream:
        with tarfile.open(fileobj=stream, mode="r|") as archive:
            for member in archive:
                if not (member.isfile() or member.isdir()):
                    raise ValueError(f"Unexpected archive member: {member.name}")
                archive.extract(member, directory, filter="data")

dataset = directory / f"{size}pfu"
expected = ("maps.npy", "starts.npy", "goals.npy")
if not all((dataset / name).is_file() for name in expected):
    raise ValueError(f"Expected {expected} in {dataset}")
dataset.rename(directory.parent / "test")
PY
echo "Dataset saved to $destination/test"
