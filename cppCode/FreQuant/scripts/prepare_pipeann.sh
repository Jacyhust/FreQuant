#!/usr/bin/env bash
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
destination=${1:-"$root/third_party/pipeann"}
if [[ -e "$destination" || -L "$destination" ]]; then
  printf 'Destination already exists: %s\n' "$destination" >&2
  exit 1
fi

mkdir -p "$(dirname "$destination")"
stage=$(mktemp -d "$(dirname "$destination")/.pipeann-XXXXXX")
trap 'rm -rf -- "$stage"' EXIT

commit=0ccf38818b16289af5217699dd7cb4fb8464dc3b
curl -fsSL "https://codeload.github.com/thustorage/PipeANN/tar.gz/$commit" |
  tar -xz --strip-components=1 -C "$stage"
patch --batch --forward -d "$stage" -p1 < "$root/experiments/large/pipeann.patch"
mv -T -- "$stage" "$destination"
printf 'Prepared PipeANN %s at %s\n' "$commit" "$destination"
