# Large-scale experiment programs

The out-of-core programs use Linux, GCC with AVX2 and FMA, Eigen, OpenMP,
Intel MKL development headers and LP64 libraries, Zstandard, and tcmalloc.
Install the standard FreQuant build dependencies plus `curl`, `patch`,
`libzstd-dev`, and `libgoogle-perftools-dev`, and install Intel MKL. If needed,
set `MKLROOT` to the MKL installation. The optional programs use the MKL
integer GEMM path for FreQuant leaf comparisons.

```bash
scripts/prepare_pipeann.sh
cmake -S . -B build/large -DCMAKE_BUILD_TYPE=Release -DFREQUANT_BUILD_LARGE=ON
cmake --build build/large -j 4
scripts/run_large_smoke.sh
```

The preparation script fetches PipeANN at
[`0ccf388`](https://github.com/thustorage/PipeANN/tree/0ccf38818b16289af5217699dd7cb4fb8464dc3b)
and applies [the patch used by the runners](../experiments/large/pipeann.patch).
The upstream [license](../experiments/large/PipeANN-LICENSE) and
[notices](../experiments/large/PipeANN-NOTICE.txt) cover that dependency.
Use `-DPIPEANN_SOURCE_DIR=/path/to/patched/pipeann` for a prepared external tree.

## Inputs

FP32 bases and queries use the [FBin format](../datasets/README.md). A uint8
base has the same header and row-major byte coordinates. Queries use FP32
and may concatenate the tuning and test splits in that order. Set `--dtype`
to `f32` or `u8` and choose `--metric l2` or `--metric mips` consistently.
MM100M uses its original 4,096-dimensional vectors and inner product.
Codes use four bits per coordinate. FreQuant also stores one FP32 squared
norm per vector to estimate inner products from squared distances.

The `exact_gt` program creates `truth.ibin` and `distances.f64bin`, recording
exact top-neighbor IDs and their distances for the same query order. It
processes the database in blocks with double-precision scoring.

## Construction and queries

The small end-to-end commands are in [the smoke script](../scripts/run_large_smoke.sh).
Use the same base, metric, and dataset identity through every stage. Supply a
stable input identity for each ordered base and query split so persisted
artifacts can be reused safely.

| Program | Operation |
|---|---|
| `pipnn_stage1` | First PiPNN partition level, sketches, and centroid |
| `pipnn_encode` | Fit and write reusable codes and norms for `frequant`, `sq4`, or `pq4` |
| `pipnn_large` | Complete construction for `fp32` or a four-bit method. The FP32 graph selects the entry point. Reuse it for the other methods. |
| `pipnn_query` | Traverse the saved graph in RAM or using direct I/O, with optional exact refinement |
| `hash_kl_query` | Build or reuse the sorted full-key FreQuant lists and sweep key lengths and list counts |
| `lsh_build`, `lsh_query` | Build and query the classical Gaussian hash control under the same search and refinement procedure |
| `stream_scan` | Blockwise full scan and top-100 refinement for quantized methods |

The MM100M PiPNN experiment uses a degree bound of 64 and search widths 100,
200, 400, and 800. The 80-worker query timings use three test passes per
setting. The quantized RAM runs use `--reranks 0`. Quantized disk queries
use `--reranks 100`; FP32 uses `--reranks 0`. Direct I/O requires a filesystem
that supports aligned reads. See the [measurement notes](revision_results.md)
for the build-time and memory accounting.
