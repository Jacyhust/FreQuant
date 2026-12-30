# FreQuant Code Release

This repository contains the code used to evaluate FreQuant, a
normalization-free, fully symmetric, distribution-aware quantization framework
for compressed-domain vector processing. The main implementation and runners
live in `cpu_cpp_baselines/`.

Large datasets, model checkpoints, result CSVs, logs, build outputs, and caches
are intentionally not included. Keep generated files under ignored directories
such as `data/`, `models/`, `results/`, `logs/`, or `build/`.

## Repository Layout

```text
.
|-- cpu_cpp_baselines/          # FreQuant implementation and CPU runners
|-- Extended-RaBitQ/            # vendored Extended-RaBitQ reference code
|-- TurboQuant-Reproduction/    # TurboQuant reproduction scripts
|-- rabitq-turboquant-comparison/
|-- llama.cpp/                  # optional KV-cache experiments
`-- README.md
```

Important FreQuant files:

- `cpu_cpp_baselines/include/frequant_cpu.hpp`: encoder, distance estimators,
   rank score, LUT path, and AVX2 code-distance kernels.
- `cpu_cpp_baselines/src/frequant_*.cpp`: standalone runners for ANN recall,
   distortion, hash indexing, HNSW construction, estimator ablations, SIMD
   checks, and attention scoring.
- `cpu_cpp_baselines/include/{exrabitq_cpu.hpp,turboquant_cpu.hpp}`: CPU
   reference baselines used by comparison runners.

## Requirements

- Linux with a C++17 compiler.
- CMake >= 3.16.
- Eigen headers. CMake searches `/usr/include/eigen3` and the vendored
   `Extended-RaBitQ/inc/third` path.
- OpenMP for multi-threaded runs, if available.
- AVX2-capable CPU. FreQuant targets are currently built with `-mavx2`.

Ubuntu example:

```bash
sudo apt-get update
sudo apt-get install -y build-essential cmake libeigen3-dev
```

## Build

From the repository root:

```bash
cmake -S cpu_cpp_baselines -B cpu_cpp_baselines/build -DCMAKE_BUILD_TYPE=Release
cmake --build cpu_cpp_baselines/build -j$(nproc)
mkdir -p results
```

The FreQuant executables are created under `cpu_cpp_baselines/build/`:

- `frequant_runner`: Method 1, Method 2, optional LUT, rank-in-hash-space, and
   collision-count ANN scoring.
- `frequant_recall_compare`: recall comparison with ExRaBitQ and TurboQuant CPU
   references.
- `frequant_recall_at_n`: candidate-pool metrics such as top1@N and top10@N.
- `frequant_distortion`: distance-estimation distortion against exact L2.
- `frequant_estimator_pool`: Method 1 full scan, direct M2 pool generation, and
   Method 2 reranking ablation.
- `frequant_hash_index`: multi-table hash index built directly from FreQuant
   codes.
- `frequant_hnsw_insert`: insertion-style HNSW graph construction and search.
- `frequant_attention`: decompression-free attention/KV scoring experiment.
- `frequant_simd_bench`: synthetic correctness and speed test for SIMD kernels.
- `frequant_frequency_self_eval` and `frequant_bucket_ablation`: frequency-model
   and bucketization ablations.

## Data Format

Data is not shipped with this repository. Most runners use `--dataset-prefix`.
If you pass `--dataset-prefix data/gist1m`, the runner expects:

```text
data/gist1m.fbin
data/gist1m_query.fbin
```

The `.fbin` format is:

```text
uint32 rows
uint32 dim
float32 data[rows][dim] in row-major order
```

Several runners also accept `--dataset NAME --dataset-root ROOT`. The loader
then searches for either `ROOT/NAME.fbin` plus `ROOT/NAME_query.fbin`, or
`ROOT/NAME.data_new`. The names `gist1m` and `sift10m` are normalized to `gist`
and `sift10M` respectively. For `.data_new`, the loader reads a three-`uint32`
header, treats the first 200 vectors as queries, and uses the remaining vectors
as database vectors.

## Quick Check Without External Data

Run the SIMD/kernel sanity benchmark:

```bash
./cpu_cpp_baselines/build/frequant_simd_bench \
   --csv-out results/frequant_simd_bench.csv
```

This synthetic check verifies that the AVX2 squared-code-distance kernels match
the scalar implementation and reports timing for several `B` and `s` settings.

## Common Setup for Dataset Runs

Set a dataset prefix without the `.fbin` extension:

```bash
DATA_PREFIX=/path/to/dataset_prefix
THREADS=16
```

For example, if your files are `/data/gist1m.fbin` and
`/data/gist1m_query.fbin`, use `DATA_PREFIX=/data/gist1m`.

## ANN Scoring With FreQuant

```bash
./cpu_cpp_baselines/build/frequant_runner \
   --dataset-prefix "$DATA_PREFIX" \
   --max-base 100000 \
   --max-query 200 \
   --s 256 \
   --B 4 \
   --p-tau 0.005 \
   --k 10 \
   --threads "$THREADS" \
   --lut 1 \
   --csv-out results/frequant_runner.csv
```

This reports Method 1 closed-form MLE, Method 2 Newton refinement, optional LUT
scoring, direct `M2` rank-in-hash-space, and collision-count scoring.

## Recall and Distortion Comparisons

Recall@k against ExRaBitQ and TurboQuant CPU references:

```bash
./cpu_cpp_baselines/build/frequant_recall_compare \
   --dataset-prefix "$DATA_PREFIX" \
   --max-base 100000 \
   --max-query 200 \
   --B 4 \
   --k 10 \
   --threads "$THREADS" \
   --csv-out results/frequant_recall_compare_B4.csv
```

Equal-byte mixed configuration, with 8-bit baseline codes and FreQuant using
more low-bit hash coordinates:

```bash
./cpu_cpp_baselines/build/frequant_recall_compare \
   --dataset-prefix "$DATA_PREFIX" \
   --max-base 100000 \
   --max-query 200 \
   --B 8 \
   --freq-B 2 \
   --freq-s-mult 4 \
   --k 10 \
   --threads "$THREADS" \
   --csv-out results/frequant_recall_compare_equal_byte.csv
```

Candidate-pool metrics:

```bash
./cpu_cpp_baselines/build/frequant_recall_at_n \
   --dataset-prefix "$DATA_PREFIX" \
   --max-base 100000 \
   --max-query 200 \
   --B 4 \
   --N 100 \
   --threads "$THREADS" \
   --csv-out results/frequant_recall_at_100.csv
```

Distance-estimation distortion:

```bash
./cpu_cpp_baselines/build/frequant_distortion \
   --dataset-prefix "$DATA_PREFIX" \
   --max-base 10000 \
   --max-query 200 \
   --B 4 \
   --threads "$THREADS" \
   --csv-out results/frequant_distortion_B4.csv
```

## Hash-Index Experiments

This builds multi-table LSH-style hash tables from FreQuant codes. Each table
samples `K` coordinates, collects collided candidates, and reranks them by the
full FreQuant rank score.

```bash
./cpu_cpp_baselines/build/frequant_hash_index \
   --dataset-prefix "$DATA_PREFIX" \
   --max-base 100000 \
   --max-query 200 \
   --B 4 \
   --low-bits 2 \
   --K 4,5,6,7 \
   --L 10,20,40 \
   --top-k 10 \
   --threads "$THREADS" \
   --csv-out results/frequant_hash_index.csv
```

The CSV reports recall, QPS, bucket sizes, candidate counts, and candidate
rates.

## HNSW Graph Construction

`frequant_hnsw_insert` compares an fp32 insertion graph with a FreQuant
compressed-domain graph. Start small before running full-base experiments.

```bash
./cpu_cpp_baselines/build/frequant_hnsw_insert \
   --dataset-prefix "$DATA_PREFIX" \
   --max-base 5000 \
   --max-query 200 \
   --M 16 \
   --efC 100 \
   --efS-list 100,200,400,800,1000 \
   --s 256 \
   --B 4 \
   --top-k 10 \
   --search-distance fp32 \
   --threads "$THREADS" \
   --csv-out results/frequant_hnsw_insert.csv
```

For a paper-style full run, set `--max-base -1`, set `--s` to the dataset
dimension, and use the full `efS` list:

```bash
./cpu_cpp_baselines/build/frequant_hnsw_insert \
   --dataset-prefix "$DATA_PREFIX" \
   --max-base -1 \
   --max-query 200 \
   --M 16 \
   --efC 100 \
   --efS-list 100,200,300,400,500,600,800,1000,2000 \
   --s 960 \
   --B 4 \
   --top-k 10 \
   --search-distance fp32 \
   --threads "$THREADS" \
   --csv-out results/frequant_hnsw_full.csv
```

## Attention / KV-Cache Scoring

Kernel-level attention scoring with dataset fallback:

```bash
./cpu_cpp_baselines/build/frequant_attention \
   --dataset-prefix "$DATA_PREFIX" \
   --max-keys 1024 \
   --max-query 32 \
   --s 256 \
   --B 4 \
   --top-attn 64 \
   --threads "$THREADS" \
   --csv-out results/frequant_attention.csv
```

With exported K/Q/V tensors in `.fbin` format:

```bash
./cpu_cpp_baselines/build/frequant_attention \
   --keys-fbin /path/to/keys.fbin \
   --queries-fbin /path/to/queries.fbin \
   --values-fbin /path/to/values.fbin \
   --max-keys 4096 \
   --max-query 128 \
   --s 256 \
   --B 4 \
   --top-attn 64 \
   --threads "$THREADS" \
   --csv-out results/frequant_attention_real_kv.csv
```

Without `--values-fbin`, the runner derives synthetic values from the key
matrix.

## Frequency-Model and Estimator Ablations

Frequency self-evaluation:

```bash
./cpu_cpp_baselines/build/frequant_frequency_self_eval \
   --dataset gist1m \
   --dataset-root /path/to/datasets \
   --max-base 100000 \
   --max-query 200 \
   --B 4 \
   --sample-pairs 200000 \
   --threads "$THREADS" \
   --csv-out results/frequant_frequency_self_eval.csv
```

Bucketization ablation:

```bash
./cpu_cpp_baselines/build/frequant_bucket_ablation \
   --dataset gist1m \
   --dataset-root /path/to/datasets \
   --max-base 100000 \
   --max-query 200 \
   --B 4 \
   --sample-pairs 200000 \
   --threads "$THREADS" \
   --csv-out results/frequant_bucket_ablation.csv
```

Estimator pool and Method 2 reranking ablation:

```bash
./cpu_cpp_baselines/build/frequant_estimator_pool \
   --dataset-prefix "$DATA_PREFIX" \
   --max-base 100000 \
   --max-query 200 \
   --s 256 \
   --B 4 \
   --k 10 \
   --candidate-N 1000 \
   --threads "$THREADS" \
   --csv-out results/frequant_estimator_pool.csv
```

## Convenience Scripts

The scripts under `cpu_cpp_baselines/scripts/` are templates from the local
paper experiments and contain machine-specific dataset paths. Edit the dataset
prefixes before running them elsewhere.

- `run_frequant.sh`: small three-part smoke path for ANN scoring, graph build,
   and attention fallback.
- `run_hnsw_figure8_full.sh`: full HNSW Recall@10-QPS run over the four paper
   datasets. It can run for a long time.

## Optional llama.cpp KV-Cache Experiments

The `llama.cpp/` tree contains experimental KV-cache quantization changes used
for comparison with FreQuant-style attention scoring. It is not needed for the
core FreQuant CPU runners above. Model weights are not included.

```bash
cmake -S llama.cpp -B llama.cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build llama.cpp/build -j$(nproc) --target llama-cli llama-perplexity
python llama.cpp/scripts/run_native_kv_quant_smoke.py --help
python llama.cpp/scripts/run_native_kv_perplexity.py --help
```

## Troubleshooting

- `Eigen/Dense` not found: install `libeigen3-dev`, or make sure the vendored
   Eigen headers under `Extended-RaBitQ/inc/third` are present.
- `Illegal instruction`: use an AVX2-capable CPU, or remove `-mavx2` from
   `cpu_cpp_baselines/CMakeLists.txt` and rebuild.
- `Failed to open fbin file`: pass the dataset prefix without the extension and
   make sure both `<prefix>.fbin` and `<prefix>_query.fbin` exist.
- Full HNSW runs are expensive. Start with `--max-base 5000` before using
   `--max-base -1`.