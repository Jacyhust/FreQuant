from __future__ import annotations

import argparse
import json
import math
import urllib.request
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


DATASET_SPECS = {
    1536: {
        "hf_repo": "Qdrant/dbpedia-entities-openai3-text-embedding-3-large-1536-1M",
        "column": "text-embedding-3-large-1536-embedding",
        "num_shards": 26,
        "dataset_name": "dbpedia1536",
    },
    3072: {
        "hf_repo": "Qdrant/dbpedia-entities-openai3-text-embedding-3-large-3072-1M",
        "column": "text-embedding-3-large-3072-embedding",
        "num_shards": 63,
        "dataset_name": "dbpedia3072",
    },
}


def download_file(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        print(f"[skip] {destination}")
        return

    tmp_destination = destination.with_suffix(destination.suffix + ".tmp")
    print(f"[download] {url}")
    with urllib.request.urlopen(url) as response, tmp_destination.open("wb") as handle:
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            handle.write(chunk)
    tmp_destination.replace(destination)


def shard_url(hf_repo: str, shard_idx: int, num_shards: int) -> str:
    shard_name = f"train-{shard_idx:05d}-of-{num_shards:05d}.parquet"
    return f"https://huggingface.co/datasets/{hf_repo}/resolve/main/data/{shard_name}?download=true"


def read_embedding_shard(path: Path, column_name: str) -> np.ndarray:
    table = pq.read_table(path, columns=[column_name])
    values = table[column_name].to_pylist()
    return np.asarray(values, dtype=np.float32)


def write_fbin(path: Path, array: np.ndarray) -> None:
    data = np.asarray(array, dtype=np.float32, order="C")
    rows, dim = data.shape
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        np.asarray([rows, dim], dtype=np.uint32).tofile(handle)
        data.tofile(handle)


def prepare_dataset(
    dim: int,
    dataset_root: Path,
    sample_size: int,
    test_size: int,
    seed: int,
    force: bool,
) -> dict[str, object]:
    if dim not in DATASET_SPECS:
        raise ValueError(f"Unsupported DBpedia dim: {dim}")
    if sample_size > 0 and sample_size <= test_size:
        raise ValueError("sample_size must be larger than test_size")

    spec = DATASET_SPECS[dim]
    raw_dir = dataset_root / "raw" / spec["dataset_name"]
    base_path = dataset_root / f"{spec['dataset_name']}.fbin"
    query_path = dataset_root / f"{spec['dataset_name']}_query.fbin"
    metadata_path = dataset_root / f"{spec['dataset_name']}_metadata.json"

    if not force and base_path.exists() and query_path.exists() and metadata_path.exists():
        print(f"[skip] prepared dataset already exists for {spec['dataset_name']}")
        return {
            "base_fbin": str(base_path),
            "query_fbin": str(query_path),
            "metadata_json": str(metadata_path),
        }

    chunks: list[np.ndarray] = []
    collected_rows = 0
    required_rows = sample_size if sample_size > 0 else 1_000_000
    num_shards_needed = max(1, math.ceil(required_rows / max(1, 1_000_000 // int(spec["num_shards"]))))

    for shard_idx in range(int(spec["num_shards"])):
        shard_name = f"train-{shard_idx:05d}-of-{int(spec['num_shards']):05d}.parquet"
        local_shard = raw_dir / shard_name
        download_file(shard_url(str(spec["hf_repo"]), shard_idx, int(spec["num_shards"])), local_shard)
        shard = read_embedding_shard(local_shard, str(spec["column"]))
        chunks.append(shard)
        collected_rows += shard.shape[0]
        print(f"[loaded] {local_shard.name}: rows={shard.shape[0]}, collected={collected_rows}")
        if collected_rows >= required_rows and shard_idx + 1 >= num_shards_needed:
            break

    all_rows = np.concatenate(chunks, axis=0)
    if sample_size <= 0:
        sample_size = all_rows.shape[0]
    if all_rows.shape[0] < sample_size:
        raise RuntimeError(
            f"Collected only {all_rows.shape[0]} rows for dim={dim}, smaller than requested sample_size={sample_size}"
        )
    if sample_size <= test_size:
        raise ValueError("collected sample_size must be larger than test_size")

    rng = np.random.default_rng(seed)
    sampled_indices = np.sort(rng.choice(all_rows.shape[0], size=sample_size, replace=False))
    sampled = np.asarray(all_rows[sampled_indices], dtype=np.float32, order="C")

    test_positions = np.sort(rng.choice(sample_size, size=test_size, replace=False))
    train_mask = np.ones(sample_size, dtype=bool)
    train_mask[test_positions] = False

    train = np.asarray(sampled[train_mask], dtype=np.float32, order="C")
    test = np.asarray(sampled[test_positions], dtype=np.float32, order="C")

    write_fbin(base_path, train)
    write_fbin(query_path, test)

    metadata = {
        "hf_repo": spec["hf_repo"],
        "column": spec["column"],
        "dataset_name": spec["dataset_name"],
        "dim": dim,
        "seed": seed,
        "sample_size": sample_size,
        "test_size": test_size,
        "collected_rows_before_sampling": int(all_rows.shape[0]),
        "train_shape": list(train.shape),
        "test_shape": list(test.shape),
        "files": {
            "base_fbin": base_path.name,
            "query_fbin": query_path.name,
        },
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"[done] {spec['dataset_name']}: train={train.shape}, test={test.shape}")
    return {
        "base_fbin": str(base_path),
        "query_fbin": str(query_path),
        "metadata_json": str(metadata_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download DBpedia OpenAI3 parquet shards and prepare .fbin files for the C++ CPU runner."
    )
    parser.add_argument("--dim", type=int, choices=sorted(DATASET_SPECS), required=True)
    parser.add_argument("--dataset-root", type=Path, default=Path("datasets"))
    parser.add_argument("--sample-size", type=int, default=101000,
                        help="Rows to sample before train/query split; use 0 for all collected rows.")
    parser.add_argument("--test-size", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    prepare_dataset(
        dim=args.dim,
        dataset_root=args.dataset_root.resolve(),
        sample_size=args.sample_size,
        test_size=args.test_size,
        seed=args.seed,
        force=args.force,
    )


if __name__ == "__main__":
    main()
