#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
BUILD_DIR=${BUILD_DIR:-$ROOT/build}
DATASET_ROOT=${DATASET_ROOT:-$ROOT/datasets}
OUT_DIR=${OUT_DIR:-$ROOT/results/runs/paper}
THREADS=${THREADS:-$(nproc)}
PHASE=${1:-all}

case "$PHASE" in
  all|fullscan|hash|insertion|rnndescent) ;;
  *) echo "Usage: $0 [all|fullscan|hash|insertion|rnndescent]" >&2; exit 2 ;;
esac

mkdir -p "$OUT_DIR/fullscan" "$OUT_DIR/hash" "$OUT_DIR/insertion/graphs" "$OUT_DIR/rnndescent/graphs"

datasets=(mnist dbpedia1m gist1m tiny5m sift10m)
prefixes=(
  "$DATASET_ROOT/mnist"
  "$DATASET_ROOT/dbpedia1536"
  "$DATASET_ROOT/gist"
  "$DATASET_ROOT/tiny5m"
  "$DATASET_ROOT/sift10M"
)
dims=(784 1536 960 384 128)
graph_bases=(-1 -1 -1 1000000 1000000)

require_prefix() {
  local prefix=$1
  if [[ ! -f "$prefix.fbin" && ! -f "$prefix.data_new" ]]; then
    echo "Missing dataset prefix: $prefix (.fbin or .data_new)" >&2
    exit 1
  fi
}

run_fullscan() {
  local dataset=$1 prefix=$2 dim=$3
  "$BUILD_DIR/packed_fullscan_bench" \
    --dataset-prefix "$prefix" --max-base -1 --max-query 200 \
    --k 10 --refine-N 100 --threads "$THREADS" --warmup 1 --repeats 3 \
    --p-tau 0.005 --ortho true --pq-m "$dim" \
    --pq-train-samples 50000 --pq-iters 8 \
    --csv-out "$OUT_DIR/fullscan/$dataset.csv"
}

run_hash() {
  local dataset=$1 prefix=$2
  "$BUILD_DIR/frequant_hash_index" \
    --dataset-prefix "$prefix" --max-base -1 --max-query 200 \
    --B 4 --low-bits 2 --K 4,5,6,7,8,9,10 --L 20,40,80,160,320 \
    --top-k 10 --threads "$THREADS" --ortho true --p-tau 0.005 \
    --csv-out "$OUT_DIR/hash/$dataset.csv"
}

run_insertion() {
  local dataset=$1 prefix=$2 dim=$3 max_base=$4
  "$BUILD_DIR/frequant_graph" \
    --dataset-prefix "$prefix" --max-base "$max_base" --max-query 200 \
    --build-style insertion --M 16 --efC 100 \
    --efS-list 100,200,400,800,1000,2000 \
    --s "$dim" --B 4 --threads "$THREADS" --ortho true \
    --parallel-build true --search-distance both \
    --search-warmup 1 --search-repeats 3 \
    --include-sq4 true --include-pq4 true --pq-m "$dim" \
    --pq-train-samples 50000 --pq-iters 8 \
    --count-build-distances true \
    --csv-out "$OUT_DIR/insertion/$dataset.csv" \
    --graph-out-prefix "$OUT_DIR/insertion/graphs/$dataset"
}

run_rnndescent() {
  local dataset=$1 prefix=$2 dim=$3 max_base=$4
  "$BUILD_DIR/frequant_graph" \
    --dataset-prefix "$prefix" --max-base "$max_base" --max-query 200 \
    --build-style rnndescent --build-only true --M 16 \
    --rnn-S 20 --rnn-R 96 --rnn-T1 2 --rnn-T2 8 \
    --rnn-block-size 128 --rnn-reverse-sample 1 \
    --join-distance-engine auto --join-update-workers "$THREADS" \
    --graph-quality-samples 64 \
    --s "$dim" --B 4 --threads "$THREADS" --ortho true \
    --include-sq4 true --include-pq4 true --pq-m "$dim" \
    --pq-train-samples 50000 --pq-iters 8 \
    --count-build-distances true \
    --csv-out "$OUT_DIR/rnndescent/$dataset.csv" \
    --graph-out-prefix "$OUT_DIR/rnndescent/graphs/$dataset"
}

for i in "${!datasets[@]}"; do
  dataset=${datasets[$i]}
  prefix=${prefixes[$i]}
  dim=${dims[$i]}
  max_base=${graph_bases[$i]}

  if [[ "$PHASE" == hash ]]; then
    case "$dataset" in
      mnist|gist1m|sift10m) ;;
      *) continue ;;
    esac
  fi
  require_prefix "$prefix"

  if [[ "$PHASE" == all || "$PHASE" == fullscan ]]; then
    run_fullscan "$dataset" "$prefix" "$dim"
  fi
  if [[ "$PHASE" == all || "$PHASE" == hash ]]; then
    case "$dataset" in
      mnist|gist1m|sift10m) run_hash "$dataset" "$prefix" ;;
    esac
  fi
  if [[ "$PHASE" == all || "$PHASE" == insertion ]]; then
    run_insertion "$dataset" "$prefix" "$dim" "$max_base"
  fi
  if [[ "$PHASE" == all || "$PHASE" == rnndescent ]]; then
    run_rnndescent "$dataset" "$prefix" "$dim" "$max_base"
  fi
done

echo "Completed phase '$PHASE'. Results: $OUT_DIR"
