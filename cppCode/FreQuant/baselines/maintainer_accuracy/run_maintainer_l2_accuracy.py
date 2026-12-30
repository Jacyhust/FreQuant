from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import statistics
import subprocess
from pathlib import Path

import numpy as np

from turbo_quant_core import (
    NORM_REDUCTION,
    generate_random_rotation,
    round_to_centroid,
)

try:
    from threadpoolctl import threadpool_limits
except ImportError:  # pragma: no cover
    from contextlib import nullcontext

    def threadpool_limits(*args, **kwargs):
        return nullcontext()


def squared_norms(matrix: np.ndarray) -> np.ndarray:
    return np.einsum("ij,ij->i", matrix, matrix, dtype=np.float32, optimize=True)


def merge_block_topk(
    best_distances: np.ndarray,
    best_ids: np.ndarray,
    block_distances: np.ndarray,
    block_start: int,
    k: int,
) -> tuple[np.ndarray, np.ndarray]:
    local_k = min(k, block_distances.shape[1])
    local_pos = np.argpartition(block_distances, kth=local_k - 1, axis=1)[:, :local_k]
    local_distances = np.take_along_axis(block_distances, local_pos, axis=1)
    local_ids = local_pos.astype(np.int64, copy=False) + block_start

    merged_distances = np.concatenate((best_distances, local_distances), axis=1)
    merged_ids = np.concatenate((best_ids, local_ids), axis=1)
    keep = np.argpartition(merged_distances, kth=k - 1, axis=1)[:, :k]
    best_distances = np.take_along_axis(merged_distances, keep, axis=1)
    best_ids = np.take_along_axis(merged_ids, keep, axis=1)
    return best_distances, best_ids


def finish_topk(best_distances: np.ndarray, best_ids: np.ndarray) -> np.ndarray:
    order = np.argsort(best_distances, axis=1)
    return np.take_along_axis(best_ids, order, axis=1)


def topk_l2(
    queries: np.ndarray,
    database: np.ndarray,
    k: int,
    base_block_size: int,
) -> np.ndarray:
    database_norms = squared_norms(database)
    query_norms = squared_norms(queries)[:, None]
    best_distances = np.full((queries.shape[0], k), np.inf, dtype=np.float32)
    best_ids = np.full((queries.shape[0], k), -1, dtype=np.int64)

    for start in range(0, database.shape[0], base_block_size):
        end = min(start + base_block_size, database.shape[0])
        distances = np.asarray(
            query_norms
            + database_norms[None, start:end]
            - np.float32(2.0) * (queries @ database[start:end].T),
            dtype=np.float32,
        )
        best_distances, best_ids = merge_block_topk(
            best_distances, best_ids, distances, start, k
        )
    return finish_topk(best_distances, best_ids)


def candidate_recall(truth: np.ndarray, candidates: np.ndarray) -> tuple[float, float]:
    top1 = np.mean(np.any(candidates == truth[:, :1], axis=1))
    overlaps = [
        len(set(truth[row].tolist()).intersection(candidates[row].tolist())) / truth.shape[1]
        for row in range(truth.shape[0])
    ]
    return float(top1), float(np.mean(overlaps))


def turbo_metrics(
    database: np.ndarray,
    queries: np.ndarray,
    truth: np.ndarray,
    variant: str,
    seed: int,
    refine_n: int,
    base_block_size: int,
) -> tuple[float, float]:
    np.random.seed(seed)
    original_norms = squared_norms(database)
    norms = np.sqrt(original_norms, dtype=np.float32)[:, None]
    unit_database = database / np.maximum(norms, 1e-12)
    rotation = generate_random_rotation(database.shape[1])
    rotated = np.asarray(unit_database @ rotation.T, dtype=np.float32, order="C")
    query_components: list[np.ndarray]
    base_components: list[np.ndarray]

    if variant == "mse":
        quantized = round_to_centroid(rotated, 4, database.shape[1])
        quantized *= norms
        query_components = [np.asarray(queries @ rotation.T, dtype=np.float32, order="C")]
        base_components = [quantized]
    elif variant == "prod":
        coarse = round_to_centroid(rotated, 3, database.shape[1])
        residual_rotation = generate_random_rotation(database.shape[1])
        cross_rotation = np.asarray(
            rotation @ residual_rotation.T, dtype=np.float32, order="C"
        )
        residual_rotated = np.asarray(
            unit_database @ residual_rotation.T - coarse @ cross_rotation,
            dtype=np.float32,
            order="C",
        )
        residual_code = np.sign(residual_rotated).astype(np.float32, copy=False)
        residual_code *= np.float32(
            math.sqrt(math.pi / 2.0)
            * NORM_REDUCTION[3]
            / math.sqrt(database.shape[1])
        )
        coarse *= norms
        residual_code *= norms
        query_components = [
            np.asarray(queries @ rotation.T, dtype=np.float32, order="C"),
            np.asarray(queries @ residual_rotation.T, dtype=np.float32, order="C"),
        ]
        base_components = [coarse, residual_code]
    else:
        raise ValueError(variant)

    del unit_database, rotated
    gc.collect()
    query_norms = squared_norms(queries)[:, None]
    best_distances = np.full((queries.shape[0], refine_n), np.inf, dtype=np.float32)
    best_ids = np.full((queries.shape[0], refine_n), -1, dtype=np.int64)
    for start in range(0, database.shape[0], base_block_size):
        end = min(start + base_block_size, database.shape[0])
        inner_products = query_components[0] @ base_components[0][start:end].T
        for query_component, base_component in zip(
            query_components[1:], base_components[1:]
        ):
            inner_products += query_component @ base_component[start:end].T
        estimated_l2 = np.asarray(
            query_norms
            + original_norms[None, start:end]
            - np.float32(2.0) * inner_products,
            dtype=np.float32,
        )
        best_distances, best_ids = merge_block_topk(
            best_distances, best_ids, estimated_l2, start, refine_n
        )
    candidates = finish_topk(best_distances, best_ids)
    return candidate_recall(truth, candidates)


def parse_rabitq_table(stdout: str) -> dict[tuple[int, int], float]:
    lines = [line.strip() for line in stdout.splitlines() if line.strip()]
    header_index = next(i for i, line in enumerate(lines) if line.startswith("t\\K"))
    columns = [int(value) for value in lines[header_index].split()[1:]]
    table: dict[tuple[int, int], float] = {}
    for line in lines[header_index + 1 : header_index + 1 + len(columns)]:
        values = line.split()
        t = int(values[0])
        for k, value in zip(columns, values[1:]):
            table[(t, k)] = float(value)
    return table


def rabitq_metrics(
    binary: Path,
    train_fvecs: Path,
    test_fvecs: Path,
    refine_n: int,
    threads: int,
) -> tuple[float, float, str]:
    command = [
        str(binary),
        "--base",
        str(train_fvecs),
        "--query",
        str(test_fvecs),
        "--bits",
        "4",
        "--metric",
        "l2",
        "--faster-quant",
        "false",
        "--ranks",
        f"1,10,{refine_n}",
        "--rotator",
        "matrix",
        "--num-threads",
        str(threads),
    ]
    process = subprocess.run(command, check=True, capture_output=True, text=True)
    table = parse_rabitq_table(process.stdout)
    return table[(1, refine_n)], table[(10, refine_n)], process.stdout


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Maintainer-code L2 accuracy control with top-N exact refinement."
    )
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--train-npy", type=Path, required=True)
    parser.add_argument("--test-npy", type=Path, required=True)
    parser.add_argument("--train-fvecs", type=Path, required=True)
    parser.add_argument("--test-fvecs", type=Path, required=True)
    parser.add_argument("--rabitq-binary", type=Path, required=True)
    parser.add_argument("--refine-N", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed-start", type=int, default=42)
    parser.add_argument("--threads", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=16, help=argparse.SUPPRESS)
    parser.add_argument("--base-block-size", type=int, default=100000)
    parser.add_argument("--truth-npy", type=Path, default=None)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    args = parser.parse_args()

    database = np.asarray(np.load(args.train_npy), dtype=np.float32, order="C")
    queries = np.asarray(np.load(args.test_npy), dtype=np.float32, order="C")
    if args.refine_N < 10 or args.refine_N > database.shape[0]:
        raise ValueError("refine-N must be between 10 and the database size")

    with threadpool_limits(limits=args.threads):
        if args.truth_npy is not None and args.truth_npy.exists():
            truth = np.asarray(np.load(args.truth_npy), dtype=np.int64)
            if truth.shape != (queries.shape[0], 10):
                raise ValueError(
                    f"truth shape {truth.shape} does not match {(queries.shape[0], 10)}"
                )
        else:
            truth = topk_l2(queries, database, 10, args.base_block_size)
            if args.truth_npy is not None:
                args.truth_npy.parent.mkdir(parents=True, exist_ok=True)
                np.save(args.truth_npy, truth)
        runs = []
        for repeat in range(args.repeats):
            seed = args.seed_start + repeat
            for variant, method in [("mse", "TurboQuant-MSE"), ("prod", "TurboQuant-Prod")]:
                top1, recall = turbo_metrics(
                    database,
                    queries,
                    truth,
                    variant,
                    seed,
                    args.refine_N,
                    args.base_block_size,
                )
                runs.append(
                    {"method": method, "repeat": repeat + 1, "seed": seed, "top1": top1, "recall": recall}
                )
                print(f"{args.dataset} {method} repeat={repeat + 1}: top1={top1:.6f} recall={recall:.6f}")

    rabitq_stdout = []
    for repeat in range(args.repeats):
        top1, recall, stdout = rabitq_metrics(
            args.rabitq_binary, args.train_fvecs, args.test_fvecs, args.refine_N, args.threads
        )
        runs.append(
            {"method": "RaBitQ", "repeat": repeat + 1, "seed": None, "top1": top1, "recall": recall}
        )
        rabitq_stdout.append(stdout)
        print(f"{args.dataset} RaBitQ repeat={repeat + 1}: top1={top1:.6f} recall={recall:.6f}")

    summaries = []
    for method in ["RaBitQ", "TurboQuant-MSE", "TurboQuant-Prod"]:
        selected = [row for row in runs if row["method"] == method]
        summaries.append(
            {
                "dataset": args.dataset,
                "method": method,
                "top1_mean": statistics.mean(row["top1"] for row in selected),
                "top1_std": statistics.pstdev(row["top1"] for row in selected),
                "recall_mean": statistics.mean(row["recall"] for row in selected),
                "recall_std": statistics.pstdev(row["recall"] for row in selected),
                "repeats": args.repeats,
                "base": int(database.shape[0]),
                "queries": int(queries.shape[0]),
                "dim": int(database.shape[1]),
                "bits": 4,
                "refine_N": args.refine_N,
            }
        )

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(
            {
                "config": vars(args) | {key: str(value) for key, value in vars(args).items() if isinstance(value, Path)},
                "runs": runs,
                "summary": summaries,
                "rabitq_stdout": rabitq_stdout,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    with args.output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=summaries[0].keys())
        writer.writeheader()
        writer.writerows(summaries)
    print(f"Wrote {args.output_csv}")


if __name__ == "__main__":
    main()
