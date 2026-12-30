# NumPy CPU adaptation of the PyTorch/CUDA TurboQuant implementation in
# https://github.com/VectorDB-NTU/rabitq-turboquant-comparison/blob/01cca3498bbd482c638252d68a4abc196811d00d/accuracy/turbo_quant.py
# The upstream implementation credits https://openreview.net/forum?id=tO3ASKZlok
# Licensed under Apache 2.0. See TurboQuant-LICENSE in this directory.

from __future__ import annotations

import math

import numpy as np


CENTROIDS = [
    np.asarray([-0.797885, 0.797885], dtype=np.float32),
    np.asarray([-1.510017, -0.4526475, 0.4526475, 1.510017], dtype=np.float32),
    np.asarray(
        [-2.1509, -1.34335, -0.75567, -0.244893, 0.244961, 0.75567, 1.34335, 2.1509],
        dtype=np.float32,
    ),
    np.asarray(
        [
            -2.7235756,
            -2.0604305,
            -1.6096783,
            -1.2484536,
            -0.9357067,
            -0.6516434,
            -0.3848085,
            -0.12730813,
            0.12730813,
            0.3848085,
            0.6516434,
            0.9357067,
            1.2484536,
            1.6096783,
            2.0604305,
            2.7235756,
        ],
        dtype=np.float32,
    ),
    np.asarray(
        [
            -3.0996535,
            -2.5120323,
            -2.1263952,
            -1.829787,
            -1.5848435,
            -1.374458,
            -1.1892526,
            -1.0232878,
            -0.872524,
            -0.7339456,
            -0.60524833,
            -0.48459405,
            -0.37025818,
            -0.26076207,
            -0.1548669,
            -0.05133244,
            0.05133244,
            0.1548669,
            0.26076207,
            0.37025818,
            0.48459405,
            0.60524833,
            0.7339456,
            0.872524,
            1.0232878,
            1.1892526,
            1.374458,
            1.5848435,
            1.829787,
            2.1263952,
            2.5120323,
            3.0996535,
        ],
        dtype=np.float32,
    ),
]
NORM_REDUCTION = [1.0, 0.60281, 0.3426687, 0.185758, 0.0974343]


def generate_random_rotation(dim: int) -> np.ndarray:
    gaussian_matrix = np.random.randn(dim, dim).astype(np.float32, copy=False)
    q, _ = np.linalg.qr(gaussian_matrix)
    return np.asarray(q, dtype=np.float32, order="C")


def round_to_centroid(data: np.ndarray, bitwidth: int, dim: int) -> np.ndarray:
    """Round to the nearest ordered centroid without materializing 16 distances."""
    centroids = CENTROIDS[bitwidth - 1] / math.sqrt(dim)
    thresholds = (centroids[:-1] + centroids[1:]) * np.float32(0.5)
    quantized = np.empty(data.shape, dtype=np.float32)

    # Chunking bounds the temporary int64 index array for multi-million-vector inputs.
    row_chunk = 65536 if data.ndim > 1 else data.shape[0]
    for start in range(0, data.shape[0], row_chunk):
        end = min(start + row_chunk, data.shape[0])
        indices = np.searchsorted(thresholds, data[start:end], side="left")
        quantized[start:end] = centroids[indices]
    return quantized


def quantize_vectors(vectors: np.ndarray, bitwidth: int, rot: np.ndarray) -> np.ndarray:
    rotated = np.asarray(vectors @ rot.T, dtype=np.float32, order="C")
    quantized = round_to_centroid(rotated, bitwidth, vectors.shape[-1])
    return np.asarray(quantized @ rot, dtype=np.float32, order="C")


def quantize_vectors_unbiased(vectors: np.ndarray, bitwidth: int, rot: np.ndarray) -> np.ndarray:
    if bitwidth == 1:
        quantized = np.zeros_like(vectors, dtype=np.float32)
    else:
        quantized = quantize_vectors(vectors, bitwidth - 1, rot)

    residual = vectors - quantized
    rand_rot = generate_random_rotation(vectors.shape[-1])
    q_residual = (np.sign(residual @ rand_rot.T) @ rand_rot) * math.sqrt(np.pi / 2.0)
    q_residual /= math.sqrt(vectors.shape[-1])
    q_residual *= NORM_REDUCTION[bitwidth - 1]
    return np.asarray(quantized + q_residual, dtype=np.float32, order="C")
