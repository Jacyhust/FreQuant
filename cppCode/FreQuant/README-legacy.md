# FreQuant experiments from the original submission

This guide records the earlier five-dataset setup and its measurements.
See the [current experiment guide](README.md) for the six datasets, ordered
LSH, and graph experiments in the SIGMOD paper.

The artifact includes the paper implementations of FreQuant, SQ4-SDC, and
PQ4-SDC; controlled fp32 paths; insertion, NN-Descent, and lock-free
RNN-Descent builders; experiment scripts; plotting scripts; and the compact CSV
files used by the paper. Datasets, generated graph files, and build products are
not committed.

## Repository layout

```text
include/                         FreQuant, packed-nibble, SQ4, and PQ4 kernels
src/                             scan, hash, graph, and SIMD experiment runners
tests/                           packed-kernel correctness test
scripts/                         data preparation and experiment entry points
baselines/maintainer_accuracy/   RaBitQ/TurboQuant accuracy-control adapters
plots/                           scripts for the paper's hash and graph figures
results/paper/                   compact CSV artifacts reported in the paper
datasets/README.md               accepted binary formats and expected prefixes
```

The publication scope deliberately excludes the earlier KV-cache/attention
prototype and obsolete development runners; the submitted paper focuses on
vector search.

## Requirements

The implementation targets Linux on an AVX2-capable x86-64 CPU.

- CMake 3.16 or newer
- A C++17 compiler
- Eigen 3
- OpenMP
- OpenBLAS with CBLAS headers
- Python 3.9 or newer for data preparation and plotting

On Ubuntu 22.04:

```bash
sudo apt-get update
sudo apt-get install -y build-essential cmake libeigen3-dev libopenblas-dev python3-venv
```

## Build and test

```bash
make
make test
```

`make smoke` additionally creates a deterministic 2K-vector FBin dataset and
runs all important paths, including packed scan, hash lookup, insertion
construction, lock-free RNN-Descent, graph serialization, SQ4/PQ4 controls, and
the SIMD microbenchmark:

```bash
THREADS=4 make smoke
```

Smoke outputs are written to `results/runs/smoke/`. They validate the artifact;
they are not paper measurements.

## Main executables

| Executable | Paper path |
|---|---|
| `packed_fullscan_bench` | fp32/FreQuant/SQ4/PQ4 full scan and top-100 exact reranking |
| `frequant_hash_index` | multi-table lookup from low-bit FreQuant coordinate residues |
| `frequant_graph` | insertion, two-phase NN-Descent, lock-free RNN-Descent, saved-graph traversal |
| `frequant_simd_bench` | packed distance-kernel correctness and throughput |
| `packed_4bit_test` | nibble packing and distance-kernel unit test |

All systems methods share the same loaders, top-k logic, graph logic, thread
count, and refinement path. FreQuant always uses an orthogonalized Gaussian
projection in the paper experiments: a Gaussian matrix is sampled first and
then orthogonalized with Householder QR.

## Datasets

The paper evaluates five datasets:

| Dataset | Cardinality | Dimension | Default prefix |
|---|---:|---:|---|
| MNIST | 60K | 784 | `datasets/mnist` |
| DBpedia1M | 1M | 1536 | `datasets/dbpedia1536` |
| GIST1M | 1M | 960 | `datasets/gist` |
| Tiny5M | 5M | 384 | `datasets/tiny5m` |
| SIFT10M | 10M | 128 | `datasets/sift10M` |

Both FBin and the local `data_new` layout are supported. Their exact binary
layouts are documented in [datasets/README.md](datasets/README.md). In the
paper, 200 queries are evaluated. Complete bases are used for full scans;
Tiny5M and SIFT10M use one-million-point prefixes for graph experiments.

The DBpedia embedding split can be prepared directly:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python scripts/prepare_dbpedia_fbin.py \
  --dim 1536 \
  --dataset-root datasets \
  --sample-size 1000000 \
  --test-size 1000 \
  --seed 42
```

This downloads the public Qdrant DBpedia OpenAI3 embedding shards, samples one
million rows, and writes 999,000 base vectors plus 1,000 held-out queries.

## Reproduce the systems experiments

The paper configuration is encoded in `scripts/run_paper_experiments.sh`:

- `B=4`, `s=d`, `p_tau=0.005`, seed 42
- top-100 refinement for full scans
- hash `K=4..10`, `L={20,40,80,160,320}`, two key bits per coordinate
- insertion `M=16`, `efConstruction=100`
- traversal `efSearch={100,200,400,800,1000,2000}`
- RNN-Descent `S=20`, `R=96`, `T1=2`, `T2=8`
- SQ4 and PQ4 at the same physical four-bits-per-coordinate budget

Build first, place all datasets under `datasets/`, and run one phase at a time:

```bash
THREADS=160 ./scripts/run_paper_experiments.sh fullscan
THREADS=160 ./scripts/run_paper_experiments.sh hash
THREADS=160 ./scripts/run_paper_experiments.sh insertion
THREADS=160 ./scripts/run_paper_experiments.sh rnndescent
```

Use `DATASET_ROOT=/path/to/datasets` and `OUT_DIR=/path/to/results` to override
the defaults. `all` runs every phase. These are full-scale CPU experiments:
SIFT10M full scan loads roughly 5 GB of vectors, DBpedia loads roughly 6 GB,
and saved graph files add several hundred MB per dataset.

The graph runner writes one row per method and search setting. It separately
reports fitting, database encoding, query encoding, construction, traversal,
distance counts, edge overlap, and sampled graph recall. Graph files start with
the `FQGRAPH1` magic value followed by node/edge counts and degree-prefixed
zero-based adjacency rows.

## RaBitQ and TurboQuant accuracy controls

The paper uses the maintainer comparison repository at commit
`01cca3498bbd482c638252d68a4abc196811d00d`. It is an accuracy control, not a
cross-language QPS comparison. The adapters in
`baselines/maintainer_accuracy/` provide the same local FBin/`data_new` loading,
L2 scoring, and top-100 exact-reranking contract.

After installing `requirements.txt`, run one or more datasets:

```bash
THREADS=160 ./scripts/run_maintainer_accuracy.sh mnist gist1m
```

With no dataset arguments, the script runs all five datasets. It checks out the
exact upstream commit under `third_party/`, builds the maintainer RaBitQ binary,
and writes results under `results/runs/maintainer_accuracy/`. The conversion
step creates both NumPy and FVecs copies and therefore requires substantial
temporary storage for the full datasets.

## Regenerate paper figures

The repository includes the compact CSV files used by the paper so figures can
be regenerated without rerunning the full experiments:

```bash
source .venv/bin/activate
python plots/plot_hash_index_tradeoff_nap_style.py
python plots/plot_hnsw_recall_qps_nap_style.py
python plots/plot_construction_bars_nap_style.py
```

Generated PDFs are written under `figures/`. The scripts use Times New Roman
when it is installed at the standard Ubuntu location and otherwise use a serif
fallback. Set `FREQUANT_TIMES_FONT=/path/to/Times_New_Roman.ttf` to provide an
explicit font file.

## Result provenance

`results/paper/` contains only text CSVs, organized by full scan, hash lookup,
insertion construction/traversal, RNN-Descent, and maintainer accuracy. These
files preserve the reported measurements while replacing machine-local dataset
paths with repository-relative prefixes. Throughput is hardware dependent;
the paper measurements were obtained on four Intel Xeon Gold 6248 CPUs with 80
physical cores and 160 hardware threads.

The central measured outcome is representation reuse rather than universal
accuracy dominance: FreQuant reaches up to 4.02x the packed full-scan throughput
of the fastest equal-budget compressed baseline and up to 5.86x faster
insertion construction than fp32 after codes are available, while native graph
traversal remains dataset dependent.
