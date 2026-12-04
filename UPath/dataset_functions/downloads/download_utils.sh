#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$root"
mkdir -p utils

gdown --no-cookies https://drive.google.com/uc?id=1LRVsTr5fPQ64AtO9gQVy6Gxtg-uAszz-
unzip street-png.zip -d utils/
rm street-png.zip

gdown --no-cookies https://drive.google.com/uc?id=1HqyJKsabLf2AS3VFPN2c7Ox05d4EMjGI
tar -xvzf json.tar.gz -C utils/
rm json.tar.gz

gdown --folder https://drive.google.com/drive/folders/1rFgFlPDtZ2akvXzsF7Cotj9SadcxQcOB -O utils/MP

gdown --no-cookies https://drive.google.com/uc?id=1PHdzdD7Z-Bv7X29nrNa7L1D1r-J23GJ5
unzip bg512-png.zip -d utils/
rm bg512-png.zip
