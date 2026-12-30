from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np


def load_fbin(path: Path, max_rows: int) -> np.ndarray:
    with path.open("rb") as handle:
        rows, dim = struct.unpack("II", handle.read(8))
        rows = min(rows, max_rows) if max_rows > 0 else rows
        values = np.fromfile(handle, dtype=np.float32, count=rows * dim)
    return np.asarray(values.reshape(rows, dim), dtype=np.float32, order="C")


def load_data_new(path: Path, max_base: int, max_query: int) -> tuple[np.ndarray, np.ndarray]:
    with path.open("rb") as handle:
        _, total_rows, dim = struct.unpack("III", handle.read(12))
        query_rows = 200
        base_rows = total_rows - query_rows
        all_queries = np.fromfile(handle, dtype=np.float32, count=query_rows * dim).reshape(
            query_rows, dim
        )
        base_rows = min(base_rows, max_base) if max_base > 0 else base_rows
        database = np.fromfile(handle, dtype=np.float32, count=base_rows * dim).reshape(
            base_rows, dim
        )
    query_rows = min(query_rows, max_query) if max_query > 0 else query_rows
    return (
        np.asarray(database, dtype=np.float32, order="C"),
        np.asarray(all_queries[:query_rows], dtype=np.float32, order="C"),
    )


def write_fvecs(path: Path, matrix: np.ndarray, chunk_rows: int = 4096) -> None:
    rows, dim = matrix.shape
    with path.open("wb") as handle:
        for start in range(0, rows, chunk_rows):
            block = matrix[start : start + chunk_rows]
            encoded = np.empty((block.shape[0], dim + 1), dtype=np.float32)
            encoded[:, 0].view(np.int32)[:] = dim
            encoded[:, 1:] = block
            encoded.tofile(handle)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert a local fbin or data_new dataset for maintainer-code accuracy runs."
    )
    parser.add_argument("--dataset-prefix", type=Path, required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-base", type=int, default=100000)
    parser.add_argument("--max-query", type=int, default=200)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    prefix = output_dir / args.dataset
    outputs = {
        "train_npy": prefix.with_name(prefix.name + "-train.npy"),
        "test_npy": prefix.with_name(prefix.name + "-test.npy"),
        "train_fvecs": prefix.with_name(prefix.name + "-train.fvecs"),
        "test_fvecs": prefix.with_name(prefix.name + "-test.fvecs"),
        "metadata": prefix.with_name(prefix.name + "-metadata.json"),
    }
    if not args.force and all(path.exists() for path in outputs.values()):
        print(f"[skip] {args.dataset}: all outputs already exist")
        return

    dataset_prefix = args.dataset_prefix.resolve()
    fbin_path = dataset_prefix.with_suffix(".fbin")
    data_new_path = dataset_prefix.with_suffix(".data_new")
    if fbin_path.exists():
        database = load_fbin(fbin_path, args.max_base)
        queries = load_fbin(
            dataset_prefix.with_name(dataset_prefix.name + "_query").with_suffix(".fbin"),
            args.max_query,
        )
        source_format = "fbin"
        source = fbin_path
    elif data_new_path.exists():
        database, queries = load_data_new(data_new_path, args.max_base, args.max_query)
        source_format = "data_new"
        source = data_new_path
    else:
        raise FileNotFoundError(f"No .fbin or .data_new file for {dataset_prefix}")

    np.save(outputs["train_npy"], database)
    np.save(outputs["test_npy"], queries)
    write_fvecs(outputs["train_fvecs"], database)
    write_fvecs(outputs["test_fvecs"], queries)
    metadata = {
        "dataset": args.dataset,
        "source": str(source),
        "source_format": source_format,
        "train_shape": list(database.shape),
        "test_shape": list(queries.shape),
        "selection": "first base vectors and held-out query file/block",
        "files": {key: str(path) for key, path in outputs.items() if key != "metadata"},
    }
    outputs["metadata"].write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(
        f"Prepared {args.dataset}: train={database.shape}, test={queries.shape}, "
        f"format={source_format}"
    )


if __name__ == "__main__":
    main()
