# Ordered FreQuant LSH lookup

The revised lookup forms a Z-order key by interleaving all bits of
the selected FreQuant code coordinates from most to least significant.
Each list independently samples \(K\) distinct coordinates and stores
sorted (key, point ID) pairs. Given a query, a binary search in each list
locates the query key. A shared priority queue visits adjacent entries by
longest common prefix. Duplicate IDs count against the entry budget, and
each distinct point is scored once using the full code. The best candidates
can then be refined by squared Euclidean distance on the original vectors.

## Run the in-memory benchmark

After building the repository (see the top-level README), generate a
synthetic dataset and run the benchmark with two key lengths and list counts.

```bash
work=$(mktemp -d)
python3 scripts/make_synthetic_fbin.py --output-prefix "$work/synthetic"
build/frequant_ordered_bench --dataset-prefix "$work/synthetic" \
    --K 2,4 --L 1,2 --entries-per-list 64 --refine-N 100 --threads 4 \
    --csv-out "$work/ordered.csv"
cat "$work/ordered.csv"
```

- Supply either `--dataset-prefix` (without the extension) or
  `--dataset` with an optional `--dataset-root`. The runner supports the
  repository's paired FBIN and DATA_NEW layouts.
- `--B` is the number of bits per code coordinate (default 4). The
  orthogonal projection uses `--s` coordinates (default input dimension).
  A key must satisfy \(K\le s\) and \(BK\le64\). The full-code squared
  difference must fit in a signed integer. The benchmark uses packed
  storage at four bits per coordinate.
- `--K` and `--L` take comma-separated lists (defaults
  `2,4,8,16` and `1,2,4,8,16,32`). For each \(K\), the benchmark
  constructs the maximum \(L\) once and reuses its first \(L\) lists for
  each setting. Use `--seed` to set the projection and list sampling
  seeds (default 42), and `--p-tau` to set the clipping fraction
  (default 0.005).
- `--entries-per-list` sets the global budget multiplier (default 32000).
  The frontier can spend up to this value times \(L\) across the active
  lists. `--refine-N` sets the maximum number of candidates refined
  (default 1000, use 0 to return the compressed ranking). `--k` sets the
  number of neighbors returned (default 10).
- Use `--max-base` and `--max-query` to limit input sizes for a local run.
  `--threads` sets the worker count (default 1). Omit `--csv-out` to write
  CSV to standard output.

QPS includes batched query encoding, lookup, full-code scoring, and optional
exact refinement. Recall uses exhaustive full-precision distances computed
outside the query timer. The index build time is for the maximum list count
shown in `index_lists_built`, shared across all \(L\) settings for a given
\(K\). The CSV reports visited entries and distinct candidates separately.

This runner is intended for a portable, in-memory Euclidean lookup
experiment. The paper's large-dataset runner stores the lists on disk,
reuses the saved encoder and exact ground truth, and uses the stated
per-dataset storage and distance configurations.
