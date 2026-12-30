# Synthetic search example

The [quick start](../README.md#run-a-search) uses these two FBin files.

| File | Rows | Dimensions |
|---|---:|---:|
| `synthetic.fbin` | 2,048 | 64 |
| `synthetic_query.fbin` | 32 | 64 |

The generator uses seed 42 and 16 clusters. To regenerate the sample from the
repository root, run

```bash
python3 cppCode/FreQuant/scripts/make_synthetic_fbin.py --output-prefix dataset/synthetic
```

See [dataset preparation](../cppCode/FreQuant/datasets/README.md) for the
benchmark data and file formats.
