# FreQuant revision experiment results

The [revision tables](../results/revision/) contain the numerical inputs for the revised evaluation figures and selected values discussed in the text. They are exports of recorded measurements. Query counts are per pass. Repeating a pass reuses the same query set. Where the measurements use multiple fitted encoders or graph builds, the tables give the aggregation scope and the number of encoders or builds. Recall and candidate fractions are on a 0–1 scale. An empty cell means that the field does not apply or was not measured for that row.

Run the checksum check from `cppCode/FreQuant/`.

```sh
(cd results/revision && sha256sum -c SHA256SUMS)
```

## Quantizer and estimators

| Published evidence | Measurements and provenance |
| --- | --- |
| [Projection ablation](../results/revision/projection_ablation.csv), Fig. 3(a,b) | Recorded Gaussian and dense orthogonal encoder runs at four bits. For each transform and dataset, the table gives medians of three fitted encoders. Each encoder contributes 20,000 random pairs for squared-distance MSE and a 1,000-query unrefined full-scan recall workload. |
| [Bucket-difference distributions](../results/revision/sd15_bucket_distribution.csv), Fig. 3(c) | Simulated Gaussian and orthogonal projections with uniform shifts and unbounded buckets, using all 16,384 coordinates of the same 1,280 SD15 pairs. The rows report the histogram means across pairs. The plotted comparison uses total variation between these averaged distributions. |
| [Clipping ablation](../results/revision/clipping_ablation.csv), Fig. 4 | Paired central- and full-range fits with the same seed-42 orthogonal rotation. MSE uses 20,000 random pairs. Unrefined full-scan recall uses 1,000 queries, with three timed passes per fit. |
| [Reconstruction error](../results/revision/clipping_reconstruction.csv), Table 3 | Mean Euclidean clipping, rounding, and total displacement divided by the dataset radius. The four conventional datasets use one pass per encoder over 100,000 sampled database vectors and 1,000 test queries, with means across three encoders. MM100M and SD15 each use one pass with one encoder, 2,048 sampled database vectors, and 100 test queries. |
| [SD15 estimator moments](../results/revision/sd15_moments.csv), Fig. 5 | Seven input dimensions and two widths, with mean signed bias and mean within-pair variance over 16 fixed pairs per dimension and width. Each pair uses 8,192 trials with random projections and uniform shifts. For orthogonal rows the table also gives the number of pairs whose measured variance falls within the bound. |
| [SD15 distance estimators](../results/revision/sd15_estimators.csv), Fig. 6 and §7.2 | Fitted four-bit codes, all input coordinates, and the same 1,280 pairs per input dimension. Candidate-pool Recall@10 ranks 20 exact neighbors and 20 random points per query. The norm-correction study supplies the accuracy panels and uses four extra bytes per vector for the original squared norm. The reference study supplies the median pair times for M2 and spherical marginal likelihood in Fig. 6(c), and the Gaussian bucket likelihood comparison in the text. |
| [SD15 dimension study](../results/revision/sd15_dimensions.csv), Fig. 7 | Medians across three encoders for dense rotation and the fast Hadamard transform. Each encoder contributes one encoding pass over 10,000 vectors, excluding fitting, and one accuracy scan with 1,000 queries over 100,000 vectors. Per-query encoding time takes the median of three passes over 100 individually timed queries for each encoder, then the median across encoders. Accuracy uses ground truth recomputed for each input dimension. |

## Full scans and ordered LSH

| Published evidence | Measurements and provenance |
| --- | --- |
| [Full scans](../results/revision/full_scan.csv), Fig. 8 | FP32, FreQuant, SQ4, and PQ4, using 160 workers and 200 queries per pass. The four conventional datasets use the median of three packed per-query scan passes. SD15 uses one resident-data pass. MM100M uses one streamed-block pass with inner product and includes reading database blocks and refinement vectors. The quantized methods refine the best 100 candidates. |
| [Refined scan accuracy](../results/revision/refined_scan_accuracy.csv), Table 4 | Four conventional datasets and top-100 exact refinement. The SDC values come from the controlled C++ comparisons. The ADC means come from the maintainer implementations in the [original release results](../results/paper/maintainer_accuracy/). Each row records its query count and repeat count. |
| [Ordered LSH](../results/revision/ordered_lsh.csv), Fig. 9 | All six revision datasets, four key lengths K, and six list counts L. Each setting permits up to 32,000 × L entry visits and refines up to 1,000 candidates. QPS is the median of three passes with 1,000 queries and 80 workers. The candidate fraction counts database vectors scored after deduplication. |
| [Paired hash encoders](../results/revision/paired_lsh.csv), Fig. 10 | The same ordered lookup, FreQuant candidate scoring, and top-1,000 refinement are shared by the FreQuant and classical Gaussian bucket encoders. Each setting has three timed passes, 1,000 queries per pass, and 80 workers. Each row records the entry budget used by both encoders. |
| [SIFT10M bucket collision control](../results/revision/sift_bucket_collision.csv), §7.4 | One fitted rotation and shared width. One pass compares collisions on 10,000 exact-neighbor pairs and 10,000 random pairs before fitting offsets, after fitting offsets, and after clipping. |

## Graph experiments

| Published evidence | Measurements and provenance |
| --- | --- |
| [Insertion and RNN-Descent construction](../results/revision/small_graph_construction.csv), Fig. 11 | Four conventional datasets, four distance representations, and 80 workers. Insertion reports the median of three saved graph builds. RNN-Descent reports one full-base, seed-42 build per represented distance. Construction excludes encoding. |
| [Insertion graph queries](../results/revision/small_graph_search.csv), Figs. 12–13 | Both traversal conditions use the same saved insertion graphs and query set. Each setting uses three timed passes of 1,000 queries on each of three builds with 80 workers. QPS is the median of the per-build medians. Native traversal uses the construction representation and refines up to 100 candidates for the quantized methods. The FP32 control uses exact distances throughout traversal. |
| [SIFT1M insertion diagnostic](../results/revision/sift1m_insertion_diagnostic.csv), §7.5 | The two recorded single-build graph configurations behind the pruning and construction-width example, with query width 2,000. The reachability columns distinguish the fraction of database vertices reached from the share of exact neighbors reachable. |
| [PiPNN construction](../results/revision/pipnn_construction.csv), Fig. 14(a,b) | MM100M with inner product. Per-build measurements include wall time and peak resident set size in KiB. FreQuant and PQ4 each have three uninterrupted timings, summarized by medians in the figure. SQ4 and FP32 each have one. The FP32 timing includes partitioning. The four-bit timings use saved partitions. |
| [PiPNN query memory](../results/revision/pipnn_query_memory.csv), Fig. 14(c,d) | Quantized RAM and disk points are byte inventories of resident adjacency lists, codes, and norms. The FP32 disk point is an approximate separate-run observation, recorded here as 820 decimal GB. |
| [PiPNN RAM and disk queries](../results/revision/pipnn_search.csv), Fig. 15 | All plotted settings use saved graphs and the median QPS from three passes of 1,000 test queries with 80 workers. Quantized RAM search uses no exact refinement. Quantized disk search reads original vectors to refine the top 100. FP32 disk search reads original vectors during traversal. The disk I/O measure is mean direct bytes read per query. |

Dataset IDs follow the benchmark inputs. `dbpedia1536` refers to the 1,536-dimensional DBpedia embeddings and `sd15` to the SD15 subset of NoiseZoo. For production-scale reruns, use the dataset preparation and benchmark instructions in the [artifact README](../README.md).
