# Results from the original submission

For the SIGMOD paper, see the [current measurement guide](../../docs/revision_results.md).
These CSV files were inputs to the earlier tables and plotting scripts. Large graph binaries, raw logs, and temporary data conversions are not
included.

| Directory | Producer |
|---|---|
| `fullscan/` | `packed_fullscan_bench` |
| `hash/` | `frequant_hash_index` |
| `insertion/` | `frequant_graph --build-style insertion` |
| `rnndescent/` | `frequant_graph --build-style rnndescent` |
| `maintainer_accuracy/` | `scripts/run_maintainer_accuracy.sh` |

Dataset paths in the first CSV column were canonicalized from machine-local
absolute paths to the default `datasets/` prefixes. Numerical measurements and
experiment parameters were not changed.
