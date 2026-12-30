#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
DATASET_ROOT=${DATASET_ROOT:-$ROOT/datasets}
OUT_DIR=${OUT_DIR:-$ROOT/results/runs/maintainer_accuracy}
UPSTREAM_DIR=${UPSTREAM_DIR:-$ROOT/third_party/rabitq-turboquant-comparison}
THREADS=${THREADS:-$(nproc)}
REPEATS=${REPEATS:-3}
COMMIT=01cca3498bbd482c638252d68a4abc196811d00d

requested=("$@")
if [[ ${#requested[@]} -eq 0 ]]; then
  requested=(mnist dbpedia1m gist1m tiny5m sift10m)
fi

if [[ ! -d "$UPSTREAM_DIR/.git" ]]; then
  mkdir -p "$(dirname "$UPSTREAM_DIR")"
  git clone https://github.com/VectorDB-NTU/rabitq-turboquant-comparison.git "$UPSTREAM_DIR"
fi
git -C "$UPSTREAM_DIR" fetch --quiet origin "$COMMIT"
git -C "$UPSTREAM_DIR" checkout --quiet "$COMMIT"
git -C "$UPSTREAM_DIR" submodule set-url RaBitQ-Library https://github.com/VectorDB-NTU/RaBitQ-Library.git
git -C "$UPSTREAM_DIR" submodule update --init --recursive
cmake -S "$UPSTREAM_DIR/ann" -B "$UPSTREAM_DIR/ann/build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$UPSTREAM_DIR/ann/build" -j "$(nproc)"

mkdir -p "$OUT_DIR/data" "$OUT_DIR/results"

prefix_for() {
  case "$1" in
    mnist) echo "$DATASET_ROOT/mnist" ;;
    dbpedia1m) echo "$DATASET_ROOT/dbpedia1536" ;;
    gist1m) echo "$DATASET_ROOT/gist" ;;
    tiny5m) echo "$DATASET_ROOT/tiny5m" ;;
    sift10m) echo "$DATASET_ROOT/sift10M" ;;
    *) echo "Unknown dataset: $1" >&2; exit 2 ;;
  esac
}

for dataset in "${requested[@]}"; do
  prefix=$(prefix_for "$dataset")
  python3 "$ROOT/baselines/maintainer_accuracy/prepare_local_accuracy_data.py" \
    --dataset-prefix "$prefix" --dataset "$dataset" \
    --output-dir "$OUT_DIR/data" --max-base -1 --max-query 200

  OPENBLAS_NUM_THREADS="$THREADS" OMP_NUM_THREADS="$THREADS" \
    python3 "$ROOT/baselines/maintainer_accuracy/run_maintainer_l2_accuracy.py" \
      --dataset "$dataset" \
      --train-npy "$OUT_DIR/data/$dataset-train.npy" \
      --test-npy "$OUT_DIR/data/$dataset-test.npy" \
      --train-fvecs "$OUT_DIR/data/$dataset-train.fvecs" \
      --test-fvecs "$OUT_DIR/data/$dataset-test.fvecs" \
      --rabitq-binary "$UPSTREAM_DIR/ann/build/bin/rabitq" \
      --refine-N 100 --repeats "$REPEATS" --threads "$THREADS" \
      --truth-npy "$OUT_DIR/results/$dataset-truth-top10.npy" \
      --output-json "$OUT_DIR/results/$dataset.json" \
      --output-csv "$OUT_DIR/results/$dataset.csv"
done

echo "Maintainer accuracy controls completed. Results: $OUT_DIR/results"
