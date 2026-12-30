# Graph experiments

The revision uses a controlled single-layer insertion builder and a relative-neighborhood descent builder. Both compare FP32, FreQuant, SQ4, and PQ4 under the same graph algorithm. The insertion and query programs support squared Euclidean distance.

The inputs are `PREFIX_base.fbin` and `PREFIX_query.fbin`. The loader also accepts `PREFIX.fbin` for the base. Each file starts with two little-endian uint32 values for the row count and dimension, followed by row-major FP32 vectors. Omit `--max-base` and `--max-query` to use all rows. The benchmark computes exact Recall@10 against the selected base and query set.

## Insertion and traversal

Build `frequant_revision_graph` and `frequant_revision_graph_query` through the repository CMake configuration. Both use Eigen and OpenMP. The following commands run a small functional check.

```bash
mkdir -p results/runs/graph-check
python3 scripts/make_synthetic_fbin.py --output-prefix results/runs/graph-check/vectors \
  --base 1024 --queries 16 --dim 32

build/frequant_revision_graph \
  --dataset-prefix results/runs/graph-check/vectors --build-style insertion \
  --M 16 --efC 200 --threads 2 --seed 42 --B 4 --p-tau 0.005 \
  --include-sq4 true --include-pq4 true --pq-m 32 --pq-iters 8 \
  --build-only true --csv-out results/runs/graph-check/build.csv \
  --graph-out-prefix results/runs/graph-check/graph

build/frequant_revision_graph_query \
  --dataset-prefix results/runs/graph-check/vectors \
  --graph-prefix results/runs/graph-check/graph --max-base 0 --max-query 0 \
  --seed 42 --threads 2 --query-threads 2 --efS-list 40,100,200 \
  --refine-list 0,100 --repeats 1 --csv-out results/runs/graph-check/query.csv
```

The build CSV separates fitting and encoding from construction time. The query program reads the four saved graphs and reconstructs their scoring models using the same seed and fitting sample. The saved-graph query path assumes the paper's full-dimensional orthogonal encoder, four bits per coordinate, and one coordinate per PQ4 subspace. Match the database rows, encoder settings, and seed in the two commands.

Use all four FP32 traversal lines at refinement depth zero to compare topology. Use the native quantizer lines at depth 100 and the FP32 topology and traversal line at depth zero for the refined search comparison. At a search width below 100 the runner keeps the best 100 visited IDs independently of the traversal queue. Each timed pass has its own CSV row, and the query QPS includes query encoding and any exact refinement.

For the full experiment, use SIFT10M, GIST1M, Tiny5M, and DBpedia. Set `--pq-m` to the input dimension, use 80 workers, and build once per seed in `41,42,43`. Use the saved graphs for three timed query passes per seed. Search widths plotted in the revision are 200, 400, 800, 2000 for SIFT; 800, 2000 for GIST; 40, 100, 200, 400, 800, 2000 for Tiny; and 40, 100, 200 for DBpedia.

## RNN-Descent

The construction experiment uses one run per dataset and representation, with seed 42, initial degree 20, pool capacity 96, two outer iterations, and eight pruning rounds per outer iteration.

The benchmark can fit and encode in process. Set `--build-style rnndescent --join-distance-engine scalar --rnn-S 20 --rnn-R 96 --rnn-T1 2 --rnn-T2 8` in the insertion command and select fresh outputs. For the measured cached-code protocol, use the mode below. It uses the same RNN-Descent core with the FP32 and encoded-vector comparators from the revision run.

```bash
build/frequant_revision_graph rnn-from-codes BASE ROWS DIM ENCODED METHOD OUTPUT THREADS
```

`BASE` is the FP32 base file and `ROWS` and `DIM` are the active count and dimension. Set `METHOD` to `fp32`, `frequant`, `sq4`, or `pq4`. For FP32, `ENCODED` can be `-`. The three quantized methods take a matching encoder output directory produced by `pipnn_encode`, with `codes.bin` and `model/meta.bin` plus `model/book.bin` for SQ4/PQ4. Use the same active rows, in order, in both files. The mode measures construction after loading those inputs into memory. `complete.json` records the parameters, edge count, elapsed time, and graph file format. Rows that fit in 96 neighbor slots use fixed-width storage, and the other graphs use variable-width `FQGRAPH1` to retain all edges.

The measured RNN-Descent binary used AVX2 and FMA. Build the graph target with `-mfma` on a CPU that supports it to select the vector FMA path for FP32 in the cached-code mode. Without that compiler flag the FP32 comparator uses scalar fused multiply-add and construction timings can differ.

The graph sources implement the graph algorithms used in the controlled experiments. The published RNN-Descent and HNSW papers describe the underlying algorithms. [RNN-Descent implementation](https://github.com/mti-lab/rnn-descent) · [HNSW implementation](https://github.com/nmslib/hnswlib)
