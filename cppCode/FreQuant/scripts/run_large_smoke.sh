#!/usr/bin/env bash
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
bin=${LARGE_BIN_DIR:-"$root/build/large/experiments/large"}
threads=${THREADS:-2}
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_THREAD_LIMIT="$threads"

mkdir -p "$root/results/runs"
out=$(mktemp -d "$root/results/runs/large-smoke-XXXXXX")
rows=2048
dim=64
queries=16
metric=mips
identity=synthetic-smoke
partition_id="pipnn_shared_v2:$identity:$rows:$dim:f32:$metric:10:3:1:42"
base="$out/vectors.fbin"
query="$out/vectors_query.fbin"
codes="$out/codes"

python3 "$root/scripts/make_synthetic_fbin.py" --output-prefix "$out/vectors" \
  --base "$rows" --queries "$queries" --dim "$dim"
"$bin/exact_gt" "$base" f32 "$metric" "$query" "$out/gt" "$threads" 100 512 "$identity"
"$bin/pipnn_stage1" "$base" "$rows" "$out/shared" "$threads" "$identity" f32 "$metric"
"$bin/pipnn_encode" "$base" "$rows" f32 "$codes" frequant 42 "$threads" "$identity"
"$bin/pipnn_large" "$base" "$rows" f32 "$metric" "$out/shared" "$partition_id" \
  "$out/fp32" fp32 - "$threads" "$rows" 64 -1 "$identity"
entry=$(python3 -c 'import struct, sys; print(struct.unpack("<QQ", open(sys.argv[1], "rb").read())[1])' \
  "$out/fp32/entrypoint.bin")
"$bin/pipnn_large" "$base" "$rows" f32 "$metric" "$out/shared" "$partition_id" \
  "$out/frequant" frequant "$codes" "$threads" "$rows" 64 "$entry" "$identity"

common=(--base "$base" --dtype f32 --metric "$metric" --method frequant
        --encoded "$codes" --query "$query" --gt "$out/gt" --threads "$threads"
        --repeats 1 --tune 0 --test "$queries")
graph=(--adj "$out/frequant/adjacency.bin" --R 64 --entry "$entry")
"$bin/pipnn_query" "${common[@]}" "${graph[@]}" --mode ram --Ls 100,200 --reranks 0 \
  --memory-gib 16 --out "$out/ram"
"$bin/pipnn_query" "${common[@]}" "${graph[@]}" --mode disk --Ls 100,200 --reranks 100 \
  --memory-gib 16 --out "$out/disk"
"$bin/stream_scan" "${common[@]}" --out "$out/scan"

lookup=(--fullscan true --mode ram --ram-refine true --R 0 --entry 0 --memory-gib 16
        --key-dims 16 --table-counts 1,2 --entries-per-table 128 --reranks 100)
"$bin/hash_kl_query" "${common[@]}" "${lookup[@]}" --index-seed 42 \
  --index-dir "$out/ordered" --reuse-index '' --out "$out/ordered_query"
"$bin/lsh_build" --base "$base" --dtype f32 --encoded "$codes" --seed 42 \
  --threads "$threads" --memory-gib 16 --index-dir "$out/classical"
"$bin/lsh_check" "$out/classical" "$base"
"$bin/lsh_query" "${common[@]}" "${lookup[@]}" \
  --index-dir "$out/classical" --out "$out/classical_query"

echo "Large-scale runner smoke test completed. Results: $out"
