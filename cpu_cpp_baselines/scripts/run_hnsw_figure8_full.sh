#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/xizhao/ANNS/vldb2027_may
BUILD_DIR="$ROOT/codes/cpu_cpp_baselines/build"
RESULTS_DIR="$ROOT/codes/cpu_cpp_baselines/results"
RUNNER="$BUILD_DIR/frequant_hnsw_insert"
EFS_LIST=100,200,300,400,500,600,800,1000,2000
THREADS=${THREADS:-16}

cd "$BUILD_DIR"

run_dataset() {
  local name=$1
  local prefix=$2
  local dim=$3
  local out="$RESULTS_DIR/hnsw_insert_${name}_full_sEqD_fp32search_efsweep_20260430.csv"

  if [[ -s "$out" && "${FORCE:-0}" != "1" ]]; then
    echo "[skip] $name already has $out"
    return
  fi

  "$RUNNER" --threads "$THREADS" \
    --dataset-prefix "$prefix" \
    --max-base -1 --max-query 200 \
    --M 16 --efC 100 --efS-list "$EFS_LIST" \
    --s "$dim" --B 4 --top-k 10 --search-distance fp32 \
    --csv-out "$out"
}

run_dataset gist1m /home/xizhao/dataset/gist 960
run_dataset sift10m /home/xizhao/dataset/sift10M 128
run_dataset dbpedia1536 /home/xizhao/dataset/dbpedia1536 1536
run_dataset dbpedia3072 /home/xizhao/dataset/dbpedia3072 3072