# Baseline Code Links

This directory stores the baseline repositories used for experiments.

## Downloaded repositories

1. Extended-RaBitQ
   - Local path: `./Extended-RaBitQ`
   - GitHub: https://github.com/VectorDB-NTU/Extended-RaBitQ
   - Clone URL: https://github.com/VectorDB-NTU/Extended-RaBitQ.git
   - Note: this is the official public repository of Extended-RaBitQ.

2. TurboQuant-Reproduction
   - Local path: `./TurboQuant-Reproduction`
   - GitHub: https://github.com/dengls24/TurboQuant-Reproduction
   - Clone URL: https://github.com/dengls24/TurboQuant-Reproduction.git
   - Note: no official TurboQuant GitHub repository was found from the paper page or GitHub repository search during this setup. This public reproduction repository was selected because it explicitly reproduces the TurboQuant paper and includes nearest-neighbor search and KV cache experiments.

## CPU status

1. Extended-RaBitQ
   - CPU-based: yes
   - Implementation style: C++ with OpenMP and AVX512
   - Current machine check: AVX512 is available on the current Xeon host, so this baseline is CPU-runnable here.

2. TurboQuant-Reproduction
   - Original status: the core quantizer was device-agnostic, but the experiment scripts defaulted to CUDA when available.
   - Local CPU support added: yes
   - Updated files:
     - `./TurboQuant-Reproduction/turboquant.py`
     - `./TurboQuant-Reproduction/experiments/exp_empirical_validation.py`
     - `./TurboQuant-Reproduction/experiments/exp_figure2_ip_vs_avgip.py`
     - `./TurboQuant-Reproduction/experiments/exp_nn_search.py`
     - `./TurboQuant-Reproduction/experiments/device_utils.py`

## CPU run examples

Run the TurboQuant smoke test on CPU:

```bash
cd ./TurboQuant-Reproduction
python turboquant.py --device cpu --threads 16
```

Run the quantization-error experiment on CPU:

```bash
cd ./TurboQuant-Reproduction
python experiments/exp_empirical_validation.py --device cpu --threads 16
```

Run the nearest-neighbor experiment on CPU:

```bash
cd ./TurboQuant-Reproduction
python experiments/exp_nn_search.py --device cpu --threads 16
```

Note: the KV-cache scripts in TurboQuant-Reproduction still target large language models and remain GPU-oriented in practice because of model size and runtime cost. The CPU changes above cover the vector-quantization and ANN evaluation path used by this project.

3. Unified CPU C++ baselines
    - Local path: `./cpu_cpp_baselines`
    - Includes:
       - `ExRaBitQCpuReference`
       - `TurboQuantMSECpu`
       - `TurboQuantProdCpu`
    - Entry point: `./cpu_cpp_baselines/build/quant_benchmark`