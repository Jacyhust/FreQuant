#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
BUILD_DIR=${BUILD_DIR:-$ROOT/build}
THREADS=${THREADS:-4}
PREFIX=${PREFIX:-$ROOT/datasets/synthetic}
OUT_DIR=${OUT_DIR:-$ROOT/results/runs/smoke}

mkdir -p "$OUT_DIR/graphs"
python3 "$ROOT/scripts/make_synthetic_fbin.py" --output-prefix "$PREFIX"

ctest --test-dir "$BUILD_DIR" --output-on-failure

"$BUILD_DIR/frequant_simd_bench" \
  --pairs 5000 \
  --csv-out "$OUT_DIR/simd.csv"

"$BUILD_DIR/packed_fullscan_bench" \
  --dataset-prefix "$PREFIX" \
  --max-base 2048 --max-query 16 \
  --k 10 --refine-N 100 --threads "$THREADS" \
  --warmup 0 --repeats 1 \
  --pq-m 64 --pq-train-samples 512 --pq-iters 3 \
  --csv-out "$OUT_DIR/fullscan.csv"

"$BUILD_DIR/frequant_hash_index" \
  --dataset-prefix "$PREFIX" \
  --max-base 2048 --max-query 16 \
  --B 4 --s 64 --low-bits 2 --K 2,3 --L 4,8 \
  --top-k 10 --threads "$THREADS" \
  --csv-out "$OUT_DIR/hash.csv"

"$BUILD_DIR/frequant_ordered_bench" \
  --dataset-prefix "$PREFIX" --max-base 2048 --max-query 16 \
  --B 4 --s 64 --K 2,4 --L 1,2 --entries-per-list 64 \
  --refine-N 100 --k 10 --threads "$THREADS" \
  --csv-out "$OUT_DIR/ordered_hash.csv"

"$BUILD_DIR/frequant_graph" \
  --dataset-prefix "$PREFIX" \
  --max-base 1024 --max-query 16 \
  --build-style insertion --M 8 --efC 32 --efS-list 16,32 \
  --s 64 --B 4 --threads "$THREADS" --ortho true \
  --include-sq4 true --include-pq4 true \
  --pq-m 64 --pq-train-samples 512 --pq-iters 3 \
  --search-warmup 0 --search-repeats 1 \
  --count-build-distances true \
  --csv-out "$OUT_DIR/insertion.csv" \
  --graph-out-prefix "$OUT_DIR/graphs/insertion"

"$BUILD_DIR/frequant_graph" \
  --dataset-prefix "$PREFIX" \
  --max-base 512 --max-query 16 \
  --build-style rnndescent --build-only true --M 8 \
  --rnn-S 8 --rnn-R 24 --rnn-T1 1 --rnn-T2 2 \
  --rnn-block-size 32 --rnn-reverse-sample 1 \
  --join-update-workers "$THREADS" --graph-quality-samples 8 \
  --s 64 --B 4 --threads "$THREADS" --ortho true \
  --include-sq4 true --include-pq4 true \
  --pq-m 64 --pq-train-samples 256 --pq-iters 2 \
  --count-build-distances true \
  --csv-out "$OUT_DIR/rnndescent.csv" \
  --graph-out-prefix "$OUT_DIR/graphs/rnndescent"

echo "Smoke test completed. Results: $OUT_DIR"
