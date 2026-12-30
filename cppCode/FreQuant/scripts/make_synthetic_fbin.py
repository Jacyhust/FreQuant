#!/usr/bin/env python3
"""Create a deterministic clustered FBin dataset for functional tests."""

from __future__ import annotations

import argparse
import random
import struct
from pathlib import Path


def write_fbin(path: Path, rows: list[list[float]]) -> None:
    if not rows or not rows[0]:
        raise ValueError("matrix must be non-empty")
    dimension = len(rows[0])
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        handle.write(struct.pack("<II", len(rows), dimension))
        for row in rows:
            if len(row) != dimension:
                raise ValueError("inconsistent row dimension")
            handle.write(struct.pack(f"<{dimension}f", *row))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-prefix", type=Path, default=Path("datasets/synthetic"))
    parser.add_argument("--base", type=int, default=2048)
    parser.add_argument("--queries", type=int, default=32)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--clusters", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if min(args.base, args.queries, args.dim, args.clusters) < 1:
        raise ValueError("base, queries, dim, and clusters must be positive")

    rng = random.Random(args.seed)
    centers = [
        [rng.gauss(0.0, 2.0) for _ in range(args.dim)]
        for _ in range(args.clusters)
    ]
    database = []
    for row_id in range(args.base):
        center = centers[row_id % args.clusters]
        database.append([value + rng.gauss(0.0, 0.35) for value in center])

    queries = []
    for query_id in range(args.queries):
        source = database[(query_id * 37) % args.base]
        queries.append([value + rng.gauss(0.0, 0.03) for value in source])

    prefix = args.output_prefix
    write_fbin(prefix.with_suffix(".fbin"), database)
    write_fbin(prefix.with_name(prefix.name + "_query").with_suffix(".fbin"), queries)
    print(f"wrote base={args.base}, queries={args.queries}, dim={args.dim} to {prefix}")


if __name__ == "__main__":
    main()
