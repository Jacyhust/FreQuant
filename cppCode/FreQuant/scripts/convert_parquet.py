#!/usr/bin/env python3
"""Ordered, local-only Parquet embedding -> raw fbin preparation.

Default: validate the manifest and print a plan; do not import Arrow/NumPy or
read vectors. --execute enables conversion. Never normalize, reorder, download,
or invent query/ground-truth splits. Output is complete only with its manifest.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path
import struct


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def manifest_entries(path: Path, input_root: Path | None) -> tuple[list[dict], str]:
    raw = path.read_bytes()
    content = json.loads(raw)
    items = content if isinstance(content, list) else content["files"]
    revision = None if isinstance(content, list) else content.get("revision")
    if not isinstance(items, list) or not items:
        raise ValueError("Manifest must contain a nonempty ordered file list")
    root = input_root or path.parent
    entries, seen = [], set()
    for position, item in enumerate(items):
        name = item.get("path", item.get("relative_path"))
        if not isinstance(name, str) or not name:
            raise ValueError(f"Entry {position} has no local path")
        source = Path(name)
        source = (source if source.is_absolute() else root / source).resolve()
        if source in seen:
            raise ValueError(f"Repeated input path: {source}")
        seen.add(source)
        size = item.get("expected_bytes", item.get("expected_size"))
        sha = item.get("sha256")
        pinned_revision = item.get("revision", revision)
        if type(size) is not int or size <= 0:
            raise ValueError(f"Entry {position} requires positive expected_bytes")
        if sha is not None and (not isinstance(sha, str) or len(sha) != 64 or any(c not in "0123456789abcdefABCDEF" for c in sha)):
            raise ValueError(f"Invalid sha256 in entry {position}")
        if not sha and (not isinstance(pinned_revision, str) or not pinned_revision):
            raise ValueError(f"Entry {position} requires sha256 or a pinned revision")
        expected_rows = item.get("expected_rows")
        if expected_rows is not None and (type(expected_rows) is not int or expected_rows <= 0):
            raise ValueError(f"Invalid expected_rows in entry {position}")
        entries.append({"input_position": position, "path": str(source), "expected_bytes": size,
                        "expected_sha256": sha.lower() if sha else None,
                        "declared_revision": pinned_revision, "expected_rows": expected_rows})
    return entries, hashlib.sha256(raw).hexdigest()


def execute(args, entries: list[dict], plan: dict) -> None:
    # Deliberately imported only after explicit execution is requested.
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    output = args.output.resolve()
    partial = Path(str(output) + ".partial")
    metadata = Path(str(output) + ".manifest.json")
    metadata_partial = Path(str(metadata) + ".partial")
    ids_path = Path(str(output) + ".ids.csv")
    ids_partial = Path(str(ids_path) + ".partial")
    for path in [output, partial, metadata, metadata_partial] + ([ids_path, ids_partial] if args.id_column else []):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite output or interrupted conversion: {path}")
    selected, planned_rows = [], 0
    for entry in entries:
        if args.row_limit and planned_rows == args.row_limit:
            break
        source = Path(entry["path"])
        before = source.stat()
        if before.st_size != entry["expected_bytes"]:
            raise ValueError(f"Input size mismatch: {source}")
        actual_sha = digest(source)
        if entry["expected_sha256"] and actual_sha != entry["expected_sha256"]:
            raise ValueError(f"Input SHA256 mismatch: {source}")
        parquet = pq.ParquetFile(source)
        columns = parquet.schema_arrow.names
        for column in [args.embedding_column] + ([args.id_column] if args.id_column else []):
            if columns.count(column) != 1:
                raise ValueError(f"Missing or ambiguous top-level column {column!r}: {source}")
        embedding_type = parquet.schema_arrow.field(args.embedding_column).type
        if not (pa.types.is_list(embedding_type) or pa.types.is_large_list(embedding_type) or pa.types.is_fixed_size_list(embedding_type)):
            raise ValueError("Embedding column must be a list of numeric coordinates")
        if not (pa.types.is_floating(embedding_type.value_type) or pa.types.is_integer(embedding_type.value_type)):
            raise ValueError("Embedding coordinates must be numeric; no string conversion")
        if args.id_column and not pa.types.is_integer(parquet.schema_arrow.field(args.id_column).type):
            raise ValueError("ID column must have an integer Arrow type")
        rows = parquet.metadata.num_rows
        if entry["expected_rows"] is not None and rows != entry["expected_rows"]:
            raise ValueError(f"Parquet row-count mismatch: {source}")
        take = min(rows, args.row_limit - planned_rows) if args.row_limit else rows
        selected.append(dict(entry, actual_sha256=actual_sha, parquet_rows=rows, selected_rows=take,
                             output_start=planned_rows, input_start=0, mtime_ns=before.st_mtime_ns))
        planned_rows += take
    if planned_rows <= 0 or planned_rows >= 2**32:
        raise ValueError("fbin requires 1..2^32-1 output rows")
    if args.row_limit and planned_rows != args.row_limit:
        raise ValueError("Input exhausted before the requested row limit")
    if args.expected_rows is not None and planned_rows != args.expected_rows:
        raise ValueError(f"Planned {planned_rows} rows, expected {args.expected_rows}")
    import shutil
    minimum_free = 8 + 4 * planned_rows * args.expected_dim
    if args.id_column:
        minimum_free += planned_rows * 48  # conservative CSV reserve for integer IDs
    output.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(output.parent).free < minimum_free:
        raise OSError("Insufficient disk space for new fbin and ID mapping")

    written, previous_id, first_id = 0, None, None
    minimum_norm, maximum_norm, sum_norm = float("inf"), 0.0, 0.0
    zeros = 0
    output_hash = hashlib.sha256()
    ids_file = ids_partial.open("x", newline="") if args.id_column else None
    id_writer = csv.writer(ids_file) if ids_file else None
    if id_writer:
        id_writer.writerow(["output_row", "source_id"])
    try:
        with partial.open("xb") as target:
            header = struct.pack("<II", planned_rows, args.expected_dim)
            target.write(header)
            output_hash.update(header)
            for selection in selected:
                source = Path(selection["path"])
                parquet = pq.ParquetFile(source)
                consumed = 0
                columns = [args.embedding_column] + ([args.id_column] if args.id_column else [])
                for batch in parquet.iter_batches(batch_size=args.batch_rows, columns=columns, use_threads=False):
                    remaining = selection["selected_rows"] - consumed
                    if remaining <= 0:
                        break
                    batch = batch.slice(0, min(batch.num_rows, remaining))
                    if batch.num_rows == 0:
                        continue
                    array = batch.column(batch.schema.get_field_index(args.embedding_column))
                    if array.null_count:
                        raise ValueError(f"Null embedding in {source} at/after row {consumed}")
                    # Batch-sized conversion only; preserve row and coordinate order.
                    with np.errstate(over="raise", invalid="raise"):
                        vectors = np.asarray(array.to_pylist(), dtype="<f4")
                    if vectors.shape != (batch.num_rows, args.expected_dim):
                        raise ValueError(f"Embedding dimension mismatch in {source}: {vectors.shape}")
                    if not np.isfinite(vectors).all():
                        raise ValueError(f"Nonfinite or non-FP32-representable embedding in {source}")
                    if args.id_column:
                        values = batch.column(batch.schema.get_field_index(args.id_column)).to_pylist()
                        for offset, value in enumerate(values):
                            if type(value) is not int:
                                raise ValueError("ID column must contain non-null integers; no implicit string conversion")
                            if previous_id is None:
                                if args.id_start is not None and value != args.id_start:
                                    raise ValueError("First ID differs from --id-start")
                                first_id = value
                            elif value <= previous_id or (args.id_policy == "contiguous" and value != previous_id + 1):
                                raise ValueError(f"ID order/duplicate/gap violation at output row {written + offset}")
                            id_writer.writerow([written + offset, value])
                            previous_id = value
                    norms = np.sqrt(np.einsum("ij,ij->i", vectors, vectors, dtype=np.float64))
                    minimum_norm = min(minimum_norm, float(norms.min()))
                    maximum_norm = max(maximum_norm, float(norms.max()))
                    sum_norm += float(norms.sum())
                    zeros += int(np.count_nonzero(norms == 0))
                    payload = vectors.tobytes(order="C")
                    target.write(payload)
                    output_hash.update(payload)
                    consumed += batch.num_rows
                    written += batch.num_rows
                if consumed != selection["selected_rows"]:
                    raise ValueError("Parquet iterator row count differs from metadata")
                after = source.stat()
                if after.st_size != selection["expected_bytes"] or after.st_mtime_ns != selection["mtime_ns"]:
                    raise ValueError("Input changed during conversion")
            if written != planned_rows:
                raise ValueError("Final output row-count mismatch")
    finally:
        if ids_file:
            ids_file.close()
    record = dict(plan, status="complete", artifact_role="raw_vectors_only_no_query_or_ground_truth_claim",
                  rows=written, dimension=args.expected_dim, output=str(output), output_sha256=output_hash.hexdigest(),
                  output_bytes=partial.stat().st_size, input_selection=selected,
                  unused_inputs=[entry["input_position"] for entry in entries[len(selected):]],
                  ordering="manifest file order, then original Parquet row order; no sorting",
                  id_mapping=({"path": str(ids_path), "sha256": digest(ids_partial), "policy": args.id_policy,
                               "first_id": first_id, "last_id": previous_id} if args.id_column else
                              {"policy": "no source IDs requested; input_selection output_start/input_start ranges map rows"}),
                  norm_summary={"min": minimum_norm, "max": maximum_norm, "mean": sum_norm / written, "zero_rows": zeros},
                  normalization_applied=False, pyarrow_version=pa.__version__, numpy_version=np.__version__)
    metadata_partial.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    # Publish metadata last: without it, a renamed data file is not complete.
    if ids_file:
        ids_partial.rename(ids_path)
    partial.rename(output)
    metadata_partial.rename(metadata)
    print(json.dumps({"status": "complete", "rows": written, "manifest": str(metadata)}))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--input-root", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--embedding-column", required=True)
    p.add_argument("--id-column")
    p.add_argument("--id-policy", choices=["contiguous", "increasing"], default="contiguous")
    p.add_argument("--id-start", type=int)
    p.add_argument("--row-limit", type=int, default=0, help="0 consumes all listed input rows")
    p.add_argument("--expected-rows", type=int)
    p.add_argument("--expected-dim", type=int, required=True)
    p.add_argument("--metric", choices=["unknown", "l2", "cosine", "ip"], default="unknown", help="metadata only; never transforms vectors")
    p.add_argument("--batch-rows", type=int, default=512)
    p.add_argument("--execute", action="store_true")
    args = p.parse_args()
    if not 0 < args.expected_dim < 2**32 or args.row_limit < 0 or args.batch_rows < 1 or (args.expected_rows is not None and args.expected_rows < 1):
        p.error("Invalid dimension, row limit, expected rows, or batch size")
    if args.id_start is not None and not args.id_column:
        p.error("--id-start requires --id-column")
    if args.id_column == args.embedding_column:
        p.error("ID and embedding columns must differ")
    entries, manifest_sha = manifest_entries(args.manifest, args.input_root)
    plan = {"status": "PLAN_ONLY_NO_VECTOR_READS", "input_manifest": str(args.manifest.resolve()),
            "input_manifest_sha256": manifest_sha, "inputs_in_fixed_order": entries,
            "output": str(args.output.resolve()), "embedding_column": args.embedding_column,
            "id_column": args.id_column, "id_policy": args.id_policy if args.id_column else None,
            "expected_dim": args.expected_dim, "row_limit": args.row_limit, "expected_rows": args.expected_rows,
            "declared_metric": args.metric, "normalization_applied": False,
            "artifact_role": "raw_vectors_only; queries/GT must be prepared and validated separately"}
    print(json.dumps(plan, indent=2))
    if args.execute:
        execute(args, entries, plan)


if __name__ == "__main__":
    main()
