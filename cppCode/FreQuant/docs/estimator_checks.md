# Projection and estimator checks

Build and test the CPU distance scale with `make test`. The normalization test
checks Gaussian and orthogonal distances, lookup-table equivalence, and the
scope of the Gaussian likelihood routine.

The following commands run the synthetic bucket-probability and moment checks
from `cppCode/FreQuant/`.

```bash
python -m pip install -r requirements.txt
python scripts/validate_model.py
python scripts/check_variance_comparison.py
```

The checks write CSV and JSON under `results/runs/model/`. The first script also
writes the probability, approximation, and convergence plots to `figures/model/`.
These simulations test the statistical model with controlled projections and
offsets. The measured fitted-code results are in [the revision tables](revision_results.md).

## Dense rotation and fast Hadamard transform

```bash
python experiments/dimension/prepare_native.py
python experiments/dimension/run_dimension.py
python experiments/dimension/run_dimension.py --execute
```

The second command lists the small synthetic configurations. The third measures
them. Native preparation validates the dense and fast Hadamard kernels, including
zero padding and norm preservation. Use `--eigen-include` if Eigen is installed
outside the default include directory.

For the SD15 encoder-cost experiment, prepare the 16,384-dimensional NoiseZoo
SD15 vectors as `datasets/sd15.fbin` and `datasets/sd15_query.fbin` using the
[dataset format](../datasets/README.md). The configuration uses the same base
rows, fit sample, and held-out queries at every coordinate prefix. Each transform
is measured using seeds 41, 42, and 43.

```bash
python experiments/dimension/run_dimension.py \
  --config experiments/dimension/sd15_cost.json
python experiments/dimension/run_dimension.py \
  --config experiments/dimension/sd15_cost.json --execute
```
