from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


RECALL_KS = [1, 2, 4, 8, 16, 32, 64]
BITS = [2, 4]
OPENAI_DIMS = [1536, 3072]
DEFAULT_REPEATS = 10
DEFAULT_TURBO_SEED_START = 42
DEFAULT_NUM_THREADS = 80

ROOT_DIR = Path(__file__).resolve().parents[2]
ANN_DIR = Path(__file__).resolve().parent
DATA_DIR = ANN_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
RESULTS_DIR = ANN_DIR / "results"
FIGURES_DIR = ANN_DIR / "figures"
BUILD_DIR = ANN_DIR / "build"
BIN_DIR = BUILD_DIR / "bin"

OPENAI_DATASETS = {
    1536: "Qdrant/dbpedia-entities-openai3-text-embedding-3-large-1536-1M",
    3072: "Qdrant/dbpedia-entities-openai3-text-embedding-3-large-3072-1M",
}

GLOVE_URL = "https://ann-benchmarks.com/glove-200-angular.hdf5"


@dataclass(frozen=True)
class DatasetSpec:
    key: str
    title: str
    train_npy: Path
    test_npy: Path
    neighbors_npy: Path | None
    train_fvecs: Path
    test_fvecs: Path
    y_min: float
    y_max: float
    y_ticks: list[float]
    plot_left_padding: int


def ensure_work_dirs() -> None:
    for path in [RAW_DATA_DIR, PROCESSED_DATA_DIR, RESULTS_DIR, FIGURES_DIR, BUILD_DIR]:
        path.mkdir(parents=True, exist_ok=True)


def l2_normalize(rows: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(rows, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return rows / norms


def write_fvecs(path: Path, array: np.ndarray) -> None:
    data = np.asarray(array, dtype=np.float32, order="C")
    n, dim = data.shape
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        for i in range(n):
            np.array([dim], dtype=np.int32).tofile(handle)
            data[i].tofile(handle)


def dump_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def dataset_specs(processed_dir: Path = PROCESSED_DATA_DIR) -> dict[str, DatasetSpec]:
    processed_dir = processed_dir.resolve()
    return {
        "audio_192": DatasetSpec(
            key="audio_192",
            title="(a) Audio - d=192",
            train_npy=processed_dir / "audio_192-normalized-train.npy",
            test_npy=processed_dir / "audio_192-normalized-test.npy",
            neighbors_npy=processed_dir / "audio_192-normalized-neighbors.npy",
            train_fvecs=processed_dir / "audio_192-normalized-train.fvecs",
            test_fvecs=processed_dir / "audio_192-normalized-test.fvecs",
            y_min=0.2,
            y_max=1.005,
            y_ticks=[0.2, 0.4, 0.6, 0.8, 1.0],
            plot_left_padding=88,
        ),
        "gist1m_960": DatasetSpec(
            key="gist1m_960",
            title="(b) GIST1M - d=960",
            train_npy=processed_dir / "gist1m_960-normalized-train.npy",
            test_npy=processed_dir / "gist1m_960-normalized-test.npy",
            neighbors_npy=processed_dir / "gist1m_960-normalized-neighbors.npy",
            train_fvecs=processed_dir / "gist1m_960-normalized-train.fvecs",
            test_fvecs=processed_dir / "gist1m_960-normalized-test.fvecs",
            y_min=0.1,
            y_max=1.005,
            y_ticks=[0.2, 0.4, 0.6, 0.8, 1.0],
            plot_left_padding=88,
        ),
        "dbpedia_1536": DatasetSpec(
            key="dbpedia_1536",
            title="(c) DBpedia - d=1536",
            train_npy=processed_dir / "dbpedia-openai3-1536-normalized-train.npy",
            test_npy=processed_dir / "dbpedia-openai3-1536-normalized-test.npy",
            neighbors_npy=processed_dir / "dbpedia-openai3-1536-normalized-neighbors.npy",
            train_fvecs=processed_dir / "dbpedia-openai3-1536-normalized-train.fvecs",
            test_fvecs=processed_dir / "dbpedia-openai3-1536-normalized-test.fvecs",
            y_min=0.85,
            y_max=1.005,
            y_ticks=[0.85, 0.875, 0.9, 0.925, 0.95, 0.975, 1.0],
            plot_left_padding=108,
        ),
        "dbpedia_3072": DatasetSpec(
            key="dbpedia_3072",
            title="(d) DBpedia - d=3072",
            train_npy=processed_dir / "dbpedia-openai3-3072-normalized-train.npy",
            test_npy=processed_dir / "dbpedia-openai3-3072-normalized-test.npy",
            neighbors_npy=processed_dir / "dbpedia-openai3-3072-normalized-neighbors.npy",
            train_fvecs=processed_dir / "dbpedia-openai3-3072-normalized-train.fvecs",
            test_fvecs=processed_dir / "dbpedia-openai3-3072-normalized-test.fvecs",
            y_min=0.85,
            y_max=1.005,
            y_ticks=[0.85, 0.875, 0.9, 0.925, 0.95, 0.975, 1.0],
            plot_left_padding=108,
        ),
    }
