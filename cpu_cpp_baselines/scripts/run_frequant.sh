#!/usr/bin/env bash
# Reproduce FreQuant smoke results on tmp/dbpedia_smoke/dbpedia1536.
# Three demos, mirroring Sec. 4 of method_outline.md:
#   1. ANN top-k recall  (Method 1 closed-form MLE / Method 2 Newton refine /
#                         Method 3 small-B LUT / rank-in-hash-space M2 /
#                         collision-count C(q,o))
#   2. Graph-index construction (compressed-compressed kNN graph via M2 ranking)
#   3. Attention / KV-cache score reconstruction (with C(q,o) prefilter)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
BUILD="$ROOT/build"
PREFIX="/home/xizhao/ANNS/vldb2027_may/tmp/dbpedia_smoke/dbpedia1536"

mkdir -p "$BUILD"
cmake -S "$ROOT" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release >/dev/null
cmake --build "$BUILD" -j --target frequant_runner frequant_graph_build frequant_attention >/dev/null

echo "=========================================================="
echo "[1/3] ANN top-k recall on dbpedia_smoke"
echo "=========================================================="
"$BUILD/frequant_runner" --dataset-prefix "$PREFIX" \
    --threads 8 --s 256 --B 4 --p-tau 0.005 --k 10 --lut 1

echo
echo "=========================================================="
echo "[2/3] kNN graph build (compressed-compressed M2 ranking)"
echo "=========================================================="
"$BUILD/frequant_graph_build" --dataset-prefix "$PREFIX" \
    --threads 8 --s 256 --B 4 --k 16 --max-base 800

echo
echo "=========================================================="
echo "[3/3] Attention / KV-cache demo"
echo "=========================================================="
"$BUILD/frequant_attention" --dataset-prefix "$PREFIX" \
    --threads 8 --s 256 --B 4 \
    --max-keys 1024 --max-query 32 --top-attn 64
