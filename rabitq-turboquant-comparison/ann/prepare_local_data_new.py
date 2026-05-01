from __future__ import annotations

import argparse
import struct
from pathlib import Path

import numpy as np

from common import PROCESSED_DATA_DIR, dump_json, ensure_work_dirs, l2_normalize, write_fvecs


def load_data_new(
    input_path: Path,
    query_count: int = 200,
    max_base: int | None = None,
    max_query: int | None = None,
) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int]]:
    with input_path.open("rb") as handle:
        header = struct.unpack("III", handle.read(12))
        _, total_count, dim = header
        total_base = total_count - query_count
        if total_base <= 0:
            raise ValueError(f"Invalid .data_new header in {input_path}: {header}")

        query_limit = min(query_count, max_query) if max_query is not None else query_count
        base_limit = min(total_base, max_base) if max_base is not None else total_base

        query = np.fromfile(handle, dtype=np.float32, count=query_count * dim).reshape(query_count, dim)
        base = np.fromfile(handle, dtype=np.float32, count=base_limit * dim).reshape(base_limit, dim)

    return np.asarray(base, dtype=np.float32, order="C"), np.asarray(
        query[:query_limit], dtype=np.float32, order="C"
    ), header


def compute_topk_neighbors(
    train_norm: np.ndarray,
    test_norm: np.ndarray,
    topk: int,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    n_queries = test_norm.shape[0]
    train_t = np.asarray(train_norm.T, dtype=np.float32, order="C")
    neighbors = np.empty((n_queries, topk), dtype=np.int32)
    distances = np.empty((n_queries, topk), dtype=np.float32)

    for start in range(0, n_queries, batch_size):
        end = min(start + batch_size, n_queries)
        scores = np.asarray(test_norm[start:end] @ train_t, dtype=np.float32)

        candidate_idx = np.argpartition(scores, kth=scores.shape[1] - topk, axis=1)[:, -topk:]
        candidate_scores = np.take_along_axis(scores, candidate_idx, axis=1)
        order = np.argsort(-candidate_scores, axis=1)

        top_idx = np.take_along_axis(candidate_idx, order, axis=1)
        top_scores = np.take_along_axis(candidate_scores, order, axis=1)

        neighbors[start:end] = top_idx.astype(np.int32, copy=False)
        distances[start:end] = (1.0 - top_scores).astype(np.float32, copy=False)
        print(f"Computed normalized-IP ground truth for queries [{start}, {end})")

    return neighbors, distances


def prepare_local_dataset(
    input_path: Path,
    dataset_key: str,
    output_dir: Path = PROCESSED_DATA_DIR,
    query_count: int = 200,
    max_base: int | None = None,
    max_query: int | None = None,
    gt_k: int = 100,
    gt_batch_size: int = 32,
    force: bool = False,
) -> dict[str, str]:
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    raw_train_path = output_dir / f"{dataset_key}-raw-train.npy"
    raw_test_path = output_dir / f"{dataset_key}-raw-test.npy"
    raw_train_fvecs = output_dir / f"{dataset_key}-raw-train.fvecs"
    raw_test_fvecs = output_dir / f"{dataset_key}-raw-test.fvecs"
    norm_train_path = output_dir / f"{dataset_key}-normalized-train.npy"
    norm_test_path = output_dir / f"{dataset_key}-normalized-test.npy"
    norm_neighbors_path = output_dir / f"{dataset_key}-normalized-neighbors.npy"
    norm_distances_path = output_dir / f"{dataset_key}-normalized-distances.npy"
    norm_train_fvecs = output_dir / f"{dataset_key}-normalized-train.fvecs"
    norm_test_fvecs = output_dir / f"{dataset_key}-normalized-test.fvecs"
    metadata_path = output_dir / f"{dataset_key}-metadata.json"

    expected_paths = [
        raw_train_path,
        raw_test_path,
        raw_train_fvecs,
        raw_test_fvecs,
        norm_train_path,
        norm_test_path,
        norm_neighbors_path,
        norm_distances_path,
        norm_train_fvecs,
        norm_test_fvecs,
        metadata_path,
    ]
    if not force and all(path.exists() for path in expected_paths):
        print(f"[skip] {dataset_key} already prepared in {output_dir}")
        return {"metadata": str(metadata_path)}

    train_raw, test_raw, header = load_data_new(
        input_path=input_path.resolve(),
        query_count=query_count,
        max_base=max_base,
        max_query=max_query,
    )
    train_norm = np.asarray(l2_normalize(train_raw), dtype=np.float32, order="C")
    test_norm = np.asarray(l2_normalize(test_raw), dtype=np.float32, order="C")
    neighbors, distances = compute_topk_neighbors(
        train_norm=train_norm,
        test_norm=test_norm,
        topk=gt_k,
        batch_size=gt_batch_size,
    )

    np.save(raw_train_path, train_raw)
    np.save(raw_test_path, test_raw)
    np.save(norm_train_path, train_norm)
    np.save(norm_test_path, test_norm)
    np.save(norm_neighbors_path, neighbors)
    np.save(norm_distances_path, distances)

    write_fvecs(raw_train_fvecs, train_raw)
    write_fvecs(raw_test_fvecs, test_raw)
    write_fvecs(norm_train_fvecs, train_norm)
    write_fvecs(norm_test_fvecs, test_norm)

    metadata = {
        "input_path": str(input_path.resolve()),
        "dataset_key": dataset_key,
        "header": list(header),
        "query_count": query_count,
        "max_base": max_base,
        "max_query": max_query,
        "gt_k": gt_k,
        "gt_batch_size": gt_batch_size,
        "raw_train_shape": list(train_raw.shape),
        "raw_test_shape": list(test_raw.shape),
        "normalized_train_shape": list(train_norm.shape),
        "normalized_test_shape": list(test_norm.shape),
        "neighbors_shape": list(neighbors.shape),
        "files": {
            "raw_train_npy": raw_train_path.name,
            "raw_test_npy": raw_test_path.name,
            "raw_train_fvecs": raw_train_fvecs.name,
            "raw_test_fvecs": raw_test_fvecs.name,
            "normalized_train_npy": norm_train_path.name,
            "normalized_test_npy": norm_test_path.name,
            "normalized_neighbors_npy": norm_neighbors_path.name,
            "normalized_distances_npy": norm_distances_path.name,
            "normalized_train_fvecs": norm_train_fvecs.name,
            "normalized_test_fvecs": norm_test_fvecs.name,
        },
        "notes": [
            "raw files are intended for accuracy and CPU quantization-time experiments",
            "normalized files and neighbors are intended for Recall@1@K experiments under inner product",
        ],
    }
    dump_json(metadata_path, metadata)

    print(
        f"Saved {dataset_key}: raw train={train_raw.shape}, raw test={test_raw.shape}, "
        f"normalized neighbors={neighbors.shape}"
    )
    return {
        "raw_train_npy": str(raw_train_path),
        "raw_test_npy": str(raw_test_path),
        "raw_train_fvecs": str(raw_train_fvecs),
        "raw_test_fvecs": str(raw_test_fvecs),
        "normalized_train_npy": str(norm_train_path),
        "normalized_test_npy": str(norm_test_path),
        "normalized_neighbors_npy": str(norm_neighbors_path),
        "normalized_distances_npy": str(norm_distances_path),
        "normalized_train_fvecs": str(norm_train_fvecs),
        "normalized_test_fvecs": str(norm_test_fvecs),
        "metadata": str(metadata_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare a local .data_new dataset into raw/normalized numpy, fvecs, and ANN ground truth."
    )
    parser.add_argument("--input", type=Path, required=True, help="Path to the input .data_new file")
    parser.add_argument("--dataset-key", type=str, required=True)
    parser.add_argument("--output-dir", type=Path, default=PROCESSED_DATA_DIR)
    parser.add_argument("--query-count", type=int, default=200)
    parser.add_argument("--max-base", type=int, default=None)
    parser.add_argument("--max-query", type=int, default=None)
    parser.add_argument("--gt-k", type=int, default=100)
    parser.add_argument("--gt-batch-size", type=int, default=32)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    ensure_work_dirs()
    prepare_local_dataset(
        input_path=args.input,
        dataset_key=args.dataset_key,
        output_dir=args.output_dir,
        query_count=args.query_count,
        max_base=args.max_base,
        max_query=args.max_query,
        gt_k=args.gt_k,
        gt_batch_size=args.gt_batch_size,
        force=args.force,
    )


if __name__ == "__main__":
    main()