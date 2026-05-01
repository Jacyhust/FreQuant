from __future__ import annotations

import argparse
import json
from pathlib import Path
from contextlib import nullcontext

import numpy as np

from common import RECALL_KS
from turbo_quant_core import generate_random_rotation, quantize_vectors, quantize_vectors_unbiased

try:
    from threadpoolctl import threadpool_limits
except ImportError:  # pragma: no cover
    def threadpool_limits(*args, **kwargs):
        return nullcontext()


def parse_k_values(raw: str) -> list[int]:
    values = [int(part.strip()) for part in raw.split(",") if part.strip()]
    if not values:
        raise ValueError("k-values must not be empty")
    return values


def recall_from_ground_truth(
    queries: np.ndarray,
    quantized_base: np.ndarray,
    ground_truth_top1: np.ndarray,
    k_values: list[int],
    batch_size: int,
) -> dict[int, float]:
    max_k = max(k_values)
    hits = {k: 0 for k in k_values}
    num_queries = queries.shape[0]

    for start in range(0, num_queries, batch_size):
        end = min(start + batch_size, num_queries)
        query_batch = queries[start:end]
        gt_batch = ground_truth_top1[start:end]

        approx_scores = np.asarray(query_batch @ quantized_base.T, dtype=np.float32)
        approx_topk = np.argpartition(approx_scores, kth=approx_scores.shape[1] - max_k, axis=1)[:, -max_k:]

        for k in k_values:
            hit_mask = (approx_topk[:, :k] == gt_batch[:, None]).any(axis=1)
            hits[k] += int(np.sum(hit_mask))

    return {k: hits[k] / num_queries for k in k_values}


def recall_from_exact_ip(
    queries: np.ndarray,
    base: np.ndarray,
    quantized_base: np.ndarray,
    k_values: list[int],
    batch_size: int,
) -> dict[int, float]:
    max_k = max(k_values)
    hits = {k: 0 for k in k_values}
    num_queries = queries.shape[0]

    for start in range(0, num_queries, batch_size):
        end = min(start + batch_size, num_queries)
        query_batch = queries[start:end]

        exact_scores = np.asarray(query_batch @ base.T, dtype=np.float32)
        exact_top1 = np.argmax(exact_scores, axis=1)

        approx_scores = np.asarray(query_batch @ quantized_base.T, dtype=np.float32)
        approx_topk = np.argpartition(approx_scores, kth=approx_scores.shape[1] - max_k, axis=1)[:, -max_k:]

        for k in k_values:
            hit_mask = (approx_topk[:, :k] == exact_top1[:, None]).any(axis=1)
            hits[k] += int(np.sum(hit_mask))

    return {k: hits[k] / num_queries for k in k_values}


def run_turboquant_recall(
    train_path: Path,
    test_path: Path,
    bitwidth: int,
    variant: str,
    seed: int,
    device: str = "cpu",
    batch_size: int = 256,
    k_values: list[int] | None = None,
    neighbors_path: Path | None = None,
    num_threads: int | None = None,
) -> dict[int, float]:
    k_values = k_values or RECALL_KS
    if device != "cpu":
        raise ValueError("This local reproduction path currently supports CPU only")

    np.random.seed(seed)

    with threadpool_limits(limits=num_threads):
        base = np.asarray(np.load(train_path), dtype=np.float32, order="C")
        queries = np.asarray(np.load(test_path), dtype=np.float32, order="C")

        dim = base.shape[1]
        rot = generate_random_rotation(dim)
        if variant == "mse":
            quantized = quantize_vectors(base, bitwidth, rot)
        elif variant == "prod":
            quantized = quantize_vectors_unbiased(base, bitwidth, rot)
        else:
            raise ValueError(f"Unsupported TurboQuant variant: {variant}")

        if neighbors_path is not None:
            neighbors = np.load(neighbors_path)
            ground_truth_top1 = neighbors[:, 0].astype(np.int64, copy=False)
            return recall_from_ground_truth(
                queries, quantized, ground_truth_top1, k_values=k_values, batch_size=batch_size
            )

        return recall_from_exact_ip(
            queries,
            base,
            quantized,
            k_values=k_values,
            batch_size=batch_size,
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Recall@1@K for TurboQuant mse/prod variants on arbitrary .npy datasets."
    )
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--neighbors", type=Path, default=None)
    parser.add_argument("--bitwidth", type=int, choices=[1, 2, 3, 4, 5], required=True)
    parser.add_argument("--variant", type=str, choices=["mse", "prod"], required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-threads", type=int, default=None)
    parser.add_argument("--k-values", type=str, default="1,2,4,8,16,32,64")
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    k_values = parse_k_values(args.k_values)
    recalls = run_turboquant_recall(
        train_path=args.train,
        test_path=args.test,
        neighbors_path=args.neighbors,
        bitwidth=args.bitwidth,
        variant=args.variant,
        seed=args.seed,
        device=args.device,
        batch_size=args.batch_size,
        k_values=k_values,
        num_threads=args.num_threads,
    )

    payload = {
        "train": str(args.train.resolve()),
        "test": str(args.test.resolve()),
        "neighbors": str(args.neighbors.resolve()) if args.neighbors else None,
        "bitwidth": args.bitwidth,
        "variant": args.variant,
        "seed": args.seed,
        "device": args.device,
        "num_threads": args.num_threads,
        "k_values": k_values,
        "recall": {str(k): recalls[k] for k in k_values},
    }

    print(
        f"Running TurboQuant-{args.variant} Recall@1@K for bitwidth={args.bitwidth} "
        f"on {args.train.name} (seed={args.seed}, device={args.device})"
    )
    for k in k_values:
        print(f"Recall@{k}: {recalls[k]:.4f}")

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        with args.output_json.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)


if __name__ == "__main__":
    main()
