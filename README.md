# The Source Code for FreQuant (SIGMOD 2027)

## Introduction

**[FreQuant: Frequency-Based Symmetric Quantization for Efficient Vector Search with Theoretical Guarantees](Report/FreQuant-Report.pdf)**<br>
Xi Zhao, Yao Tian, Zhoujin Tian, Kai Huang, and Xiaofang Zhou<br>
*Proceedings of the ACM on Management of Data*, Vol. 5, No. 1 (SIGMOD 2027)

[Paper with proofs](Report/FreQuant-Report.pdf) · [C++ implementation](cppCode/FreQuant/) · [Experiment guide](cppCode/FreQuant/README.md) · [Measurements](cppCode/FreQuant/docs/revision_results.md)

FreQuant encodes each vector as a sequence of bucket numbers. It estimates
distance by summing squared differences between corresponding buckets.
The same packed code supports full scans, ordered LSH lookup, graph construction,
and graph search.

## Compilation

The CPU implementation targets x86-64 Linux with AVX2. It uses C++17, CMake
3.16 or newer, Eigen, OpenMP, and OpenBLAS. The smoke test also uses Python 3.
On Ubuntu 22.04, run

```bash
sudo apt-get update
sudo apt-get install -y git build-essential cmake libeigen3-dev libopenblas-dev python3
git clone https://github.com/Jacyhust/FreQuant.git
cd FreQuant/cppCode/FreQuant
make test JOBS=4
```

## Usage

### Run a search

From `cppCode/FreQuant/`, run ordered LSH lookup on the [included sample](dataset/).
The command prints one CSV row for each combination of key length and list
count. It reports recall against exact nearest neighbors and queries per second.

```bash
./build/frequant_ordered_bench --dataset-prefix ../../dataset/synthetic \
  --B 4 --K 2,4 --L 1,2 --entries-per-list 64 --refine-N 100 --k 10 --threads 4
```

| Parameter | Meaning |
|---|---|
| `--dataset-prefix` | Path to the input pair without the file extension |
| `--B` | Bits per quantized coordinate |
| `--K`, `--L` | Coordinates per key and number of sorted lists |
| `--entries-per-list` | The search can visit up to this value times `L` entries across all lists |
| `--refine-N` | Maximum candidates to rerank using the original vectors |
| `--k` | Number of neighbors to return |
| `--threads` | Number of worker threads |

### Test the other search paths

```bash
THREADS=4 make smoke JOBS=4
```

The smoke test writes six CSV files to `results/runs/smoke/`. For the paper
experiments, see the guides for [ordered LSH](cppCode/FreQuant/docs/ordered_lookup.md),
[insertion and RNN-Descent](cppCode/FreQuant/docs/revision_graphs.md),
[PiPNN and large-scale scans](cppCode/FreQuant/docs/large_scale.md), and
[projection and distance estimation](cppCode/FreQuant/docs/estimator_checks.md).

## Dataset

The [synthetic sample](dataset/) has 2,048 database vectors and 32 queries,
each with 64 coordinates. To use your own vectors, supply `<prefix>.fbin` and
`<prefix>_query.fbin`. Each file starts with the row count and dimension as
two little-endian unsigned 32-bit integers, followed by row-major float32 data.

The paper evaluates SIFT10M, GIST1M, Tiny5M, DBpedia, MM100M, and SD15.
See [dataset preparation](cppCode/FreQuant/datasets/README.md) for input
formats and [the measurements](cppCode/FreQuant/results/revision/) for the
data behind the figures and tables.

## Reference

```bibtex
@article{ZhaoFreQuant2027,
  author     = {Xi Zhao and Yao Tian and Zhoujin Tian and Kai Huang and Xiaofang Zhou},
  title      = {{FreQuant}: Frequency-Based Symmetric Quantization for Efficient
                Vector Search with Theoretical Guarantees},
  journal    = {Proc. ACM Manag. Data},
  volume     = {5},
  number     = {1},
  articleno  = {27},
  year       = {2027}
}
```

## Earlier code

The [original README](README-legacy.md) covers the earlier implementation
in [cpu_cpp_baselines](cpu_cpp_baselines/) and its companion projects.
