# FreQuant: Frequency-Based Symmetric Quantization for Efficient Vector Search with Theoretical Guarantees

This directory contains the CPU implementation and experiments for the
[FreQuant paper](../../Report/FreQuant-Report.pdf) (SIGMOD 2027). FreQuant turns ordered Euclidean-LSH bucket
differences into a packed symmetric code. One code representation supports
refined linear scan, hash filtering and ranking, proximity-graph construction,
and native graph traversal.

## Build and test

Run all commands in this guide and its linked experiment guides from
`cppCode/FreQuant/`. See the [installation instructions](../../README.md#compilation)
for Linux dependencies.

```bash
make test JOBS=4
THREADS=4 make smoke JOBS=4
```

The smoke test creates a small synthetic dataset and writes six CSV files
under `results/runs/smoke/`.

## Experiments

| Path | Experiment |
|---|---|
| [Ordered lookup](docs/ordered_lookup.md) | Full bucket numbers in Z-order keys, common-prefix search, symmetric candidate scoring, and exact refinement |
| [Controlled graphs](docs/revision_graphs.md) | Single-layer insertion, RNN-Descent, and native versus shared FP32 traversal on saved graphs |
| [Large-scale experiments](docs/large_scale.md) | PiPNN construction, RAM and disk queries, persisted ordered LSH and classical hash controls, and streaming scans |
| [Projection and estimator checks](docs/estimator_checks.md) | Dense orthogonal and randomized Hadamard encoding, Gaussian bucket probabilities, and orthogonal moment checks |
| [Revision measurements](docs/revision_results.md) | Compact CSVs, measurement protocols, and a SHA-256 manifest |

The CPU implementation also corrects absolute distance scaling for orthogonal
codes. For a full orthogonal rotation the decoded-center distance is
`w * sqrt(M2)`. Candidate ranking continues to use the integer score `M2`.

## Data and results

See [data formats and preparation](datasets/README.md) for FBin and
`data_new`. The [measurement files](results/revision/) include the data
used in the paper figures and tables. Verify all 18 files with

```bash
(cd results/revision && sha256sum -c SHA256SUMS)
```

## Earlier experiments

The [earlier experiment guide](README-legacy.md) documents the original
five-dataset study, low-bit hash lookup, and the scripts that produced
`results/paper/`. For the ordered lookup in the SIGMOD paper, use
`frequant_ordered_bench` or `hash_kl_query`.
