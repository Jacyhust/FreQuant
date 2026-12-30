# Dataset layout

The [example dataset](../../../dataset/) is synthetic. Obtain the benchmark datasets separately. The C++ runners accept either
of the following layouts, where `<prefix>` is passed to `--dataset-prefix`.

The revision also uses [MM100M](https://huggingface.co/datasets/VDBBench/multimodal-embedding-100M)
and the SD15 subset of [NoiseZoo](https://huggingface.co/datasets/chentasker/NoiseZoo).
`scripts/convert_parquet.py` converts local vector columns from an ordered,
pinned Parquet manifest to FBin. Run it with `--help` for the manifest and input
options. Keep the benchmark's base order and query split when producing
ground truth. The [large-scale runner guide](../docs/large_scale.md) specifies
the accepted query and ground-truth files.

## FBin

```text
<prefix>.fbin
<prefix>_query.fbin
```

Each file starts with two little-endian `uint32` values (`rows`, `dimension`),
followed by `rows * dimension` row-major `float32` values.

## data_new

```text
<prefix>.data_new
```

The file starts with three little-endian `uint32` values (`element_bytes`,
`rows`, `dimension`), followed by row-major `float32` vectors. The first 200
vectors are queries and the remaining vectors are the database.

The original five-dataset scripts use these default prefixes.

| Dataset | Prefix |
|---|---|
| MNIST | `datasets/mnist` |
| DBpedia1M | `datasets/dbpedia1536` |
| GIST1M | `datasets/gist` |
| Tiny5M | `datasets/tiny5m` |
| SIFT10M | `datasets/sift10M` |

`scripts/prepare_dbpedia_fbin.py` downloads the DBpedia embedding shards used by
the paper and creates the FBin pair. `scripts/make_synthetic_fbin.py` creates a
small deterministic dataset for functional testing.
