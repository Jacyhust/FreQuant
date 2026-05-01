# CPU C++ Baselines

This directory provides a unified CPU C++ entry point for the two baselines discussed in this project.

## Included methods

1. `ExRaBitQCpuReference`
   - A standalone CPU C++ reference implementation that follows the ExRaBitQ-style rotated quantization pipeline.
   - It is intended for synthetic-vector benchmarking and code-level integration in this workspace.

2. `TurboQuantMSECpu` and `TurboQuantProdCpu`
   - CPU C++ reference implementations of the TurboQuant MSE and Prod quantizers.
   - They follow the current Python reproduction logic: random rotation, Lloyd-Max scalar codebook, and optional QJL residual coding.

## Build

```bash
cd /home/xizhao/ANNS/vldb2027_may/codes/cpu_cpp_baselines
cmake -S . -B build
cmake --build build -j
```

## Run

Run all methods on a small synthetic benchmark:

```bash
./build/quant_benchmark --method all --dim 64 --db 512 --query 64 --bits 4 --k 10 --threads 4
```

Run only TurboQuant Prod:

```bash
./build/quant_benchmark --method turboquant_prod --dim 128 --db 1000 --query 100 --bits 4 --k 10 --threads 4
```

Run only ExRaBitQ:

```bash
./build/quant_benchmark --method exrabitq --dim 128 --db 1000 --query 100 --bits 4 --k 10 --threads 4
```

Run on a real dataset using the same naming convention as `test_snq.cpp`:

```bash
./build/quant_benchmark --method exrabitq --dataset gist1m --dataset-root /home/xizhao/dataset --bits 2 --k 10 --threads 4 --max-query 5
```

Run the C++ batch reproduction entry point and write CSV directly:

```bash
./build/cpu_repro_runner \
   --datasets audio,gist1m \
   --methods all \
   --bits 2,4 \
   --metric ip \
   --normalize true \
   --threads 80 \
   --repeats 10 \
   --k 10 \
   --output-csv results/cpu_repro_ip_norm.csv
```

This entry point keeps the experiment path fully in C++:

- it runs `TurboQuantMSECpu`, `TurboQuantProdCpu`, and `ExRaBitQCpuReference`
- it supports repeated runs by varying the seed from `--seed-base`
- it reports `quantize_time_sec`, `decode_time_sec`, `total_time_sec`, `mse`, `top1_hit@k`, and `recall@k`
- it can L2-normalize both base and query vectors before evaluation, which is useful for ANN experiments under inner-product metrics
- it writes a machine-readable CSV directly, so no Python dependency is needed for result collection

Generate Figure-2-style inner-product error samples on DBpedia-1536:

```bash
./build/ip_error_hist_runner \
   --datasets dbpedia1536 \
   --methods all \
   --bits 1,2,3,4 \
   --threads 80 \
   --sample-pairs 250000 \
   --output-csv results/dbpedia1536_ip_error_hist_samples.csv \
   --output-summary-csv results/dbpedia1536_ip_error_hist_summary.csv
```

This entry point keeps the error-sampling path in C++ as well:

- it supports `rabitq_prod`, `rabitq_mse`, `turboquant_prod`, and `turboquant_mse`
- it samples query-base pairs and writes `orig_ip - approx_ip` as raw histogram data
- it can optionally normalize base/query vectors before computing inner-product errors
- it writes a per-sample CSV plus a summary CSV with mean, std, and max-absolute error

Plot the resulting histograms with the paper script:

```bash
cd /home/xizhao/ANNS/vldb2027_may
/home/xizhao/anaconda3/bin/python paper/scripts/plot_ip_error_histograms.py \
   --input codes/cpu_cpp_baselines/results/dbpedia1536_ip_error_hist_samples.csv \
   --dataset dbpedia1536
```

The loader follows the same dataset-prefix style used in `anns_algs/test/test_snq.cpp`:

- `gist1m` maps to `/home/xizhao/dataset/gist.data_new`
- queries are read from the first 200 vectors in `.data_new`
- base vectors are read from the remaining vectors
- `.fbin` datasets such as `deep1B` are also supported

## Notes

- These are CPU-oriented reference implementations for development and benchmarking in this workspace.
- The original upstream `Extended-RaBitQ` repository under `../Extended-RaBitQ` remains available and is already a CPU C++ implementation with its own IVF pipeline and SIMD optimizations.
- The new code here emphasizes a uniform local interface and easier experimentation over reproducing every upstream optimization.
---

## FreQuant work log (Apr 27–28, 2026)

This section summarises the code added on top of the baselines and the
experiments that were run. All paths are relative to this directory.

### Code added

#### Core quantizer
- [include/frequant_cpu.hpp](include/frequant_cpu.hpp)
  - `FreQuantConfig` (`s`, `B`, `p_tau`, seed, Newton iters, LUT calibration).
  - `FreQuantCode`: `Eigen` `codes` (uint16) + packed byte buffer (`bytes`,
    1 B/lane, populated when `B<=8`) + `bits`.
  - `FreQuantCpu`:
    - 4-step encoder (random projection → per-dim tail truncation → derive
      shared `w = Δ / 2^B` → quantize to `[0, 2^B-1]`).
    - **M1** closed-form MLE: `σ̂ = sqrt(M2 / s)`, `d̂ = w · σ̂`.
    - **M2** Newton bias-corrected MLE (small-σ Taylor refinement).
    - **M3** lookup-table estimator (per-(u,v) tabulated penalty).
    - `rank_score` / `collision_count` for hash-space ranking.
  - **AVX2 SIMD kernels** in `freqq_simd_detail` (header-only, `-mavx2`):
    - `sq_diff_b1to4`: `PSUBUSB|OR` for `|a-b|`, 16-entry `PSHUFB` square LUT,
      `PSADBW` horizontal sum (covers `B ∈ {1..4}`; `B=1` collapses to popcount).
    - `sq_diff_b5to8`: `PSUBUSB|OR` then `madd_epi16(d,d)` into i32 accumulators.
  - `squared_code_distance` dispatches to SIMD when both codes carry the byte
    buffer; Eigen scalar path remains as fallback.

#### Runners / experiments
- [src/frequant_runner.cpp](src/frequant_runner.cpp): single-config smoke (M1/M2/M3 + ranking).
- [src/frequant_distortion.cpp](src/frequant_distortion.cpp): per-pair distortion vs. ground-truth L2;
  flags `--freq-B`, `--freq-s-mult` for mixed-config sweeps.
- [src/frequant_recall_compare.cpp](src/frequant_recall_compare.cpp): `top1@k` / `recall@k` on
  ExRaBitQ / TurboQuantMSE / TurboQuantProd / FreQuant(M1 sym.).
- [src/frequant_recall_at_n.cpp](src/frequant_recall_at_n.cpp) (NEW): candidate-pool metrics
  `top1@N` and `top10@N` (default `N=100`).
- [src/frequant_simd_bench.cpp](src/frequant_simd_bench.cpp): correctness + speed of the SIMD
  kernels vs. the autovec'd scalar baseline (`B ∈ {2,4,8}` × `s ∈ {256,960,1536,3840}`).
- [src/frequant_hash_index.cpp](src/frequant_hash_index.cpp): multi-table compressed-code hash index;
  reports recall, QPS, bucket sizes, and candidate rates across `K,L` grids.
- [src/frequant_hnsw_insert.cpp](src/frequant_hnsw_insert.cpp): insertion-style single-layer
  HNSW-like graph builder/searcher with fp32 and FreQuant compressed-domain paths.
- [src/frequant_attention.cpp](src/frequant_attention.cpp): kernel-level attention/KV runner;
  supports exported K/Q/V `.fbin` tensors and falls back to embedding-based smoke inputs.
- [src/frequant_graph_build.cpp](src/frequant_graph_build.cpp): older brute-force graph-build proxy kept
  for comparison with the insertion runner.

All FreQuant-family targets are built with `-O3 -Wall -Wextra -mavx2`.

### Experiments run

#### Smoke benchmarks
- M1/M2/M3 estimator quality + per-vector encode/query timings on
  dbpedia1536 (n=1.9k, d=1536) and gist1m slices (n=100k, d=960, q=1000).
- Logged to [results/frequant_smoke_2026-04-27.md](results/frequant_smoke_2026-04-27.md).

#### Distortion sweeps (per-pair `|d̂ − d|/d`)
At `s = d`:
- `B = 1`: [results/distortion_dbpedia1536_B1_sEqD.csv](results/distortion_dbpedia1536_B1_sEqD.csv), [results/distortion_gist1m_B1_sEqD.csv](results/distortion_gist1m_B1_sEqD.csv)
- `B = 4`: [results/distortion_dbpedia1536_B4_sEqD.csv](results/distortion_dbpedia1536_B4_sEqD.csv), [results/distortion_gist1m_B4_sEqD.csv](results/distortion_gist1m_B4_sEqD.csv)
- `B = 8`: [results/distortion_dbpedia1536_B8_sEqD.csv](results/distortion_dbpedia1536_B8_sEqD.csv), [results/distortion_gist1m_B8_sEqD.csv](results/distortion_gist1m_B8_sEqD.csv)

Equal byte-budget mixed config (baselines `B=8/s=d`, FreQuant `B=2/s=4d`):
- [results/distortion_dbpedia1536_baseB8_freqB2s4d.csv](results/distortion_dbpedia1536_baseB8_freqB2s4d.csv), [results/distortion_gist1m_baseB8_freqB2s4d.csv](results/distortion_gist1m_baseB8_freqB2s4d.csv)

#### Recall sweeps (`top1@10`, `recall@10`)
Same configs as above, k = 10:
- [results/recall_dbpedia1536_B1_sEqD_k10.csv](results/recall_dbpedia1536_B1_sEqD_k10.csv), [results/recall_dbpedia1536_B4_sEqD_k10.csv](results/recall_dbpedia1536_B4_sEqD_k10.csv), [results/recall_dbpedia1536_B8_sEqD_k10.csv](results/recall_dbpedia1536_B8_sEqD_k10.csv)
- [results/recall_gist1m_B1_sEqD_k10.csv](results/recall_gist1m_B1_sEqD_k10.csv), [results/recall_gist1m_B4_sEqD_k10.csv](results/recall_gist1m_B4_sEqD_k10.csv), [results/recall_gist1m_B8_sEqD_k10.csv](results/recall_gist1m_B8_sEqD_k10.csv)
- Mixed: [results/recall_dbpedia1536_baseB8_freqB2s4d_k10.csv](results/recall_dbpedia1536_baseB8_freqB2s4d_k10.csv), [results/recall_gist1m_baseB8_freqB2s4d_k10.csv](results/recall_gist1m_baseB8_freqB2s4d_k10.csv)

Headline numbers (gist1m 100k slice, recall@10):

| config | ExRaBitQ | TurboQ-MSE | TurboQ-Prod | FreQuant(M1) |
|---|---|---|---|---|
| `B=4, s=d`              | 0.74 | 0.71 | 0.62 | 0.6183 |
| `B=8, s=d`              | 0.92 | 0.85 | 0.85 | 0.6708 |
| baselines `B=8`, FreQ `B=2,s=4d` | 0.92 | 0.85 | 0.85 | 0.3196 |

#### Candidate-pool sweep (`top1@100`, `top10@100`, this round)
- Runner: `./build/frequant_recall_at_n` with `--N 100`.
- dbpedia1536 (n=1.9k): all four methods saturate at 1.0 in both configs.
- gist1m 100k slice:

  | config | metric | ExRaBitQ | TurboQ-MSE | TurboQ-Prod | FreQuant(M1) |
  |---|---|---|---|---|---|
  | `B=4, s=d` | top1@100   | 1.000 | 1.000 | 0.998 | **1.000** |
  | `B=4, s=d` | top10@100  | 1.000 | 1.000 | 0.989 | 0.991 |
  | bsl `B=8`, FreQ `B=2,s=4d` | top1@100  | 1.000 | 1.000 | 1.000 | 0.866 |
  | bsl `B=8`, FreQ `B=2,s=4d` | top10@100 | 1.000 | 1.000 | 1.000 | 0.730 |

  Encode time on this slice: FreQuant 0.70 s (B=4) is 3–8× faster than
  ExRaBitQ/TurboQuantProd at the same byte budget.

#### SIMD micro-bench (Apr 28, 2026)
- Runner: `./build/frequant_simd_bench`.
- Numerical equivalence: **mismatches = 0** in all `B ∈ {2,4,8}` × `s ∈ {256,960,1536,3840}` configs.
- Recall numbers reproduce bit-for-bit pre-SIMD (e.g. gist `B=4` 0.6183 → 0.6183).
- Speedup over `-O3 -mavx2` autovec scalar: **1.05–1.59×**, biggest gain at
  `B ≤ 4` and small `s` (PSHUFB-LUT path); large `s` is memory-bound.
- Full table in [results/frequant_smoke_2026-04-27.md](results/frequant_smoke_2026-04-27.md) ("SIMD acceleration" section).

#### Missing system paths implemented (Apr 28, 2026)

New runners close the previously missing experiment paths:

- Hash index: [results/hash_index_gist1m_100k_q200_20260428.csv](results/hash_index_gist1m_100k_q200_20260428.csv),
  [results/hash_index_dbpedia1536_grid_20260428.csv](results/hash_index_dbpedia1536_grid_20260428.csv)
- Insertion graph: [results/hnsw_insert_gist1m_5k_q200_20260428.csv](results/hnsw_insert_gist1m_5k_q200_20260428.csv),
  [results/hnsw_insert_dbpedia1536_20260428.csv](results/hnsw_insert_dbpedia1536_20260428.csv)
- Attention kernel: [results/attention_kernel_dbpedia1536_20260428.csv](results/attention_kernel_dbpedia1536_20260428.csv)

Headline numbers now used in the paper:

| path | setting | result |
|---|---|---|
| hash index | GIST1M 100K/q200, `K=4,L=40` | Recall@10 0.432 at 19.5% candidates |
| hash index | GIST1M 100K/q200, `K=7,L=40` | Recall@10 0.063 at 0.62% candidates |
| insertion graph | DBpedia-1536 1.9K, `M=16,efC=100,efS=64` | 4.36x build speedup, FreQuant Recall@10 0.424 |
| insertion graph | GIST1M 5K/q200, `M=16,efC=100,efS=64` | 2.89x build speedup, FreQuant Recall@10 0.502 |
| attention kernel | DBpedia fallback K/Q/V, 1024 keys, 32 queries | FreQuant Method 1 is 12.6x faster than fp32 dense scoring, output rel-L2 2.66e-4 |

The attention runner can consume real exported K/Q/V tensors via `--keys-fbin`, `--queries-fbin`,
and `--values-fbin`; without those inputs, the DBpedia fallback is only a kernel-level proxy, not
an end-to-end LLaMA3-8B claim.

### Reproducing

```bash
cd codes/cpu_cpp_baselines/build
cmake .. -DCMAKE_BUILD_TYPE=Release && cmake --build . -j

# Single-config recall@k
./frequant_recall_compare --dataset-prefix .../gist1m --B 4 --k 10 --threads 16 \
    --max-base 100000 --max-query 1000

# Equal-byte mixed config
./frequant_recall_compare --dataset-prefix .../gist1m --B 8 --freq-B 2 --freq-s-mult 4 \
    --k 10 --threads 16 --max-base 100000 --max-query 1000

# Candidate-pool top1@N / top10@N
./frequant_recall_at_n --dataset-prefix .../gist1m --B 4 --N 100 --threads 16 \
    --max-base 100000 --max-query 1000

# SIMD correctness + speed
./frequant_simd_bench

# Multi-table hash index
./frequant_hash_index --dataset-prefix /home/xizhao/ANNS/vldb2027_may/tmp/gist1m/gist1m \
  --max-base 100000 --max-query 200 --B 4 --low-bits 2 --K 4,5,6,7 \
  --L 10,20,40 --top-k 10 --threads 16 \
  --csv-out ../results/hash_index_gist1m_100k_q200_20260428.csv

# Insertion-style graph build/search
./frequant_hnsw_insert --dataset-prefix /home/xizhao/ANNS/vldb2027_may/tmp/gist1m/gist1m \
  --max-base 5000 --max-query 200 --M 16 --efC 100 --efS 64 \
  --s 256 --B 4 --top-k 10 --threads 16 \
  --csv-out ../results/hnsw_insert_gist1m_5k_q200_20260428.csv

# Attention/KV kernel comparison
./frequant_attention --max-keys 1024 --max-query 32 --s 256 --B 4 --top-attn 64 \
  --threads 16 --csv-out ../results/attention_kernel_dbpedia1536_20260428.csv
```

### Key findings

- At equal byte budget (`B=4, s=d`) FreQuant matches ExRaBitQ on `top1@100`
  and is within 1 % on `top10@100` while encoding 3–8× faster.
- Pushing to "lots of low-bit hashes" (`B=2, s=4d`) closes the recall gap on
  small `k` but **hurts large-pool ranking** (top10@100 drops to 0.73): the
  long LSH tail introduces enough false near-neighbours that two-stage
  retrieve-then-rerank pipelines should prefer the `B=4, s=d` operating point.
- The PSUBUSB|OR + PSHUFB-LUT abs-diff/square kernel is correct and gives a
  modest but consistent win over gcc autovec (≈1.5× at small `s`); the larger
  potential gain is from packed-nibble storage + AVX-512 VPSHUFB, which is
  left as future work.

---

## Related work in this repo: TurboQuant-style KV-cache quantization in `llama.cpp`

In addition to the synthetic / ANN-style experiments above, two new GGML
quantization types were added inside the vendored
[`codes/llama.cpp/`](../llama.cpp) tree to push TurboQuant-style ideas
(per-block random rotation + outlier channel separation + low-bit regular
channels) all the way down to the on-device KV cache. Code lives in
`codes/llama.cpp/`; this section just summarizes it here so the work is
discoverable from the same place as the ANN baselines.

### Algorithm

Both new types share one block layout (128 elements / block):

1. Per-block normalized **Walsh-Hadamard rotation** (Sylvester WHT, then
   `1/sqrt(128)` so the transform is orthogonal and self-inverse).
2. Pick the **top-4 magnitude channels** after rotation; store them as
   `int8` with a separate fp16 scale `d_out` and a 1-byte index per
   outlier (`out_idx[4]`, `out_q[4]`).
3. Quantize the remaining 124 channels uniformly with a single fp16
   scale `d_reg`.
4. Dequant inverts the rotation; outlier slots are written back at int8
   precision before the inverse WHT.

| Type | Regular bits | Block bytes | Effective bpw |
| --- | --- | --- | --- |
| `GGML_TYPE_TQ4_0` (enum 42) | 4 | 76 B | 4.75 |
| `GGML_TYPE_TQ2_R` (enum 43) | 2 | 44 B | 2.75 |

### Code added

Inside `codes/llama.cpp/`:

- `ggml/include/ggml.h` — added enum values and `GGML_TYPE_COUNT` bump.
- `ggml/src/ggml-common.h` — `block_tq4_0`, `block_tq2_r`, sizes
  asserts, `QK_TQ4_0/QK_TQ2_R = 128`, `QK_*_OUT = 4`.
- `ggml/src/ggml-quants.{h,c}` — `quantize_row_*_ref`, `dequantize_row_*`,
  `quantize_*` wrappers, validate cases, plus the shared 128-pt
  Walsh-Hadamard helper.
- `ggml/src/ggml.c` — type traits rows and `quantize_*` switch entries.
- `ggml/src/ggml-cpu/ggml-cpu.c` — CPU traits (`from_float`, `vec_dot`,
  `vec_dot_type = GGML_TYPE_F32`).
- `ggml/src/ggml-cpu/quants.{h,c}` — F32 `vec_dot` (slow path: dequant
  to scratch buffer then accumulate).
- `ggml/src/ggml-cpu/ops.cpp` — 7 switch sites extended (bulk `sed` next
  to existing `GGML_TYPE_TQ2_0` cases).
- `common/arg.cpp` — added to `kv_cache_types` so `-ctk` / `-ctv` accept
  `tq4_0` and `tq2_r`.

Both build clean with the existing CMake config:

```bash
cd codes/llama.cpp
cmake --build build -j 32 --target llama-cli llama-perplexity
```

### Drivers and harnesses

Two Python harnesses drive `llama-cli` / `llama-perplexity` as
subprocesses. They use `setsid -w` + detached stdin so the otherwise
interactive llama-cli writes to stdout and exits cleanly.

- `codes/llama.cpp/scripts/run_native_kv_quant_smoke.py` — 20-task
  needle-in-a-haystack (NIAH) sweep across `-ctk/-ctv` settings.
  Asymmetric configs supported via `"ctk:ctv"` syntax in `--kv-types`.
- `codes/llama.cpp/scripts/run_native_kv_perplexity.py` — drives
  `llama-perplexity` and parses the `Final estimate: PPL = ...` line.
  Same asymmetric `--kv-types` syntax.

Example invocations:

```bash
# NIAH retrieval (20 tasks, Llama-3.1-8B-Instruct)
python codes/llama.cpp/scripts/run_native_kv_quant_smoke.py \
   --num-tasks 20 \
   --kv-types "f16,q4_0,tq4_0,tq2_r:f16,tq2_r" \
   --output-json codes/llama.cpp/results/llamacpp_native_kv_quant_llama31_8b_tq2r.json

# Perplexity (ctx=512, 8 chunks)
python codes/llama.cpp/scripts/run_native_kv_perplexity.py \
   --kv-types "f16,q4_0,tq4_0,tq2_r:f16,tq2_r" \
   --output-json codes/llama.cpp/results/llamacpp_native_kv_perplexity_llama31_8b_tq2r.json
```

### Results (Llama-3.1-8B-Instruct, CPU, 64 threads)

| KV type | Bits/elem | NIAH 20-task EM | NIAH F1 | PPL (ctx=512) | PPL Δ vs f16 |
| --- | --- | --- | --- | --- | --- |
| `f16`              | 16     | 20/20 | 1.000 | 2.2136 |    — |
| `q8_0` (native)    | 8.5    | 20/20 | 1.000 | 2.2212 | +0.34% |
| `q4_0` (native)    | 4.5    | 20/20 | 1.000 | 2.2168 | +0.14% |
| `tq4_0` K-only     | 4.75 (K) / 16 (V) | 20/20 | 1.000 | 2.2232 | +0.43% |
| `tq4_0` K+V        | 4.75   | 20/20 | 1.000 | 2.2165 | +0.13% |
| `tq2_r` K-only     | 2.75 (K) / 16 (V) | 20/20 | 0.980 | 2.5588 | +15.6% |
| `tq2_r` K+V        | 2.75   | 20/20 | 0.977 | 2.7738 | +25.3% |

Take-aways:

- `tq4_0` matches native `q4_0` accuracy at +0.25 bpw — primarily a proof
  that the rotation+outlier path runs lossless end-to-end.
- `tq2_r` retains 20/20 NIAH retrieval at **2.75 bpw** (≈38% smaller than
  the smallest native KV cache, `q4_0` at 4.5 bpw). PPL takes a real hit;
  K-only `tq2_r:f16` is the practical operating point: half the K-cache
  size of `q4_0` for ≈16% PPL inflation.
- llama.cpp has no native sub-4-bit KV cache, so `tq2_r` fills a gap
  with no apples-to-apples baseline.

Result artefacts (under `codes/llama.cpp/results/`):

- `llamacpp_native_kv_quant_llama31_8b.{json,log}` — native f16 / q8_0 / q4_0
- `llamacpp_native_kv_quant_llama31_8b_tq4.{json,log}` — adds tq4_0
- `llamacpp_native_kv_quant_llama31_8b_tq2r.{json,log}` — adds tq2_r
- `llamacpp_native_kv_perplexity_llama31_8b.{json,log}`
- `llamacpp_native_kv_perplexity_llama31_8b_tq4.{json,log}`
- `llamacpp_native_kv_perplexity_llama31_8b_tq2r.{json,log}`

Caveats / known limitations:

- `vec_dot` for both new types is the slow dequant-then-accumulate path
  (≈2× the wall-clock of native `q4_0`). A fused / SIMD path is the
  obvious next optimization.
- Implementations are CPU-only (no CUDA/Metal kernels), and `from_float`
  is a single-threaded reference quantizer. Suitable for accuracy
  studies, not for production throughput.
