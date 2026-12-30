#!/usr/bin/env python3
"""Prepare/execute an explicit FreQuant dimension reference benchmark.

Default is plan-only. No numerical dependencies, input arrays or workers are
loaded until --execute is supplied. Validation status is recorded separately.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import resource
import struct
import subprocess
import sys
import time


HERE = Path(__file__).resolve().parent
NP = None
NATIVE = None
WORKERS = 80
FLOAT_POINTER = None
INT8_POINTER = None


def absolute(path):
    p = Path(path)
    return p if p.is_absolute() else (HERE / p).resolve()


def read_config(path):
    with Path(path).open(encoding="utf-8") as handle:
        config = json.load(handle)
    if config["mode"] not in ("cost", "quality"):
        raise ValueError("mode must be cost or quality")
    if config["bits"] not in (2, 4, 8):
        raise ValueError("this reference runner supports 2/4/8-bit symbols")
    if not 0 <= config["tail_fraction"] < 1:
        raise ValueError("tail_fraction must be in [0,1)")
    if config["base_batch_rows"] < 1 or config["query_batch_rows"] < 1:
        raise ValueError("batch sizes must be positive")
    for field in ("fit_rows", "query_rows", "single_query_samples", "timing_repeats", "blas_threads"):
        if config[field] < 1:
            raise ValueError(field + " must be positive")
    if config["mode"] == "cost" and config["base_rows"] < 1:
        raise ValueError("base_rows must be positive")
    if config["mode"] == "cost" and config.get("cost_source"):
        source = config["cost_source"]
        if source["coordinate_selection"] != "prefix":
            raise ValueError("real cost inputs require explicit prefix coordinates")
        if config["fit_rows"] > config["base_rows"]:
            raise ValueError("fit_rows must not exceed active cost base_rows")
        if any(d > source["dimension"] for d in config["dimensions"]):
            raise ValueError("cost dimensions cannot exceed source dimensions")
    if config["mode"] == "quality":
        if config["quality_query_batch_rows"] < 1 or config["minimum_test_queries"] < 1:
            raise ValueError("quality query counts must be positive")
        if config.get("base_rows_limit", 100000) < 1:
            raise ValueError("base_rows_limit must be positive")
        if config.get("fit_source", "active_base_sample") not in ("active_base_sample", "external_training_pool"):
            raise ValueError("fit_source must explicitly select active base or external training pool")
    return config


def make_tasks(config):
    inputs = ([{"id": config.get("cost_source", {}).get("id", "synthetic_cost"),
                "dimension": d, "status": "ready"}
               for d in config["dimensions"]]
              if config["mode"] == "cost" else config["datasets"])
    tasks = []
    for dataset in inputs:
        for seed in config["seeds"]:
            for transform in dataset.get("transforms", config["transforms"]):
                if transform not in ("dense_orthogonal", "randomized_hadamard"):
                    raise ValueError("unknown transform: " + transform)
                dimension = dataset["dimension"]
                if dimension <= 0:
                    raise ValueError("dimension must be positive")
                output_dim = (dimension if transform == "dense_orthogonal"
                              else 1 << (dimension - 1).bit_length())
                run_id = f"{dataset['id']}_d{dimension}_{transform}_s{seed}"
                matrix_bytes = 4 * dimension * dimension if transform == "dense_orthogonal" else output_dim
                tasks.append({"run_id": run_id, "mode": config["mode"],
                              "dataset": dataset, "dimension": dimension,
                              "active_base_rows": dataset.get("base_rows_limit", config.get("base_rows_limit")) if config["mode"] == "quality" else config["base_rows"],
                              "output_dimension": output_dim,
                              "padding_dimensions": output_dim - dimension,
                              "bits": config["bits"], "seed": seed,
                              "transform": transform,
                              "packed_bytes_per_vector": (output_dim * config["bits"] + 7) // 8,
                              "transform_parameter_bytes": matrix_bytes,
                              "dense_qr_working_memory_estimate_bytes": 6 * matrix_bytes if transform == "dense_orthogonal" else 0,
                              "status": dataset.get("status", "needs_data")})
    return tasks


def rss_bytes():
    # Linux ru_maxrss is KiB. On macOS it is bytes.
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform == "darwin" else value * 1024)


def open_fbin(path):
    path = absolute(path)
    with path.open("rb") as handle:
        header = handle.read(8)
    if len(header) != 8:
        raise ValueError(f"invalid fbin header: {path}")
    n, d = struct.unpack("<ii", header)
    if n < 1 or d < 1 or path.stat().st_size != 8 + 4 * n * d:
        raise ValueError(f"invalid standard float32 fbin size/header: {path}")
    return NP.memmap(path, mode="r", offset=8, dtype="<f4", shape=(n, d))


def finite_batch(array):
    result = NP.asarray(array, dtype=NP.float32, order="C")
    if not NP.isfinite(result).all():
        raise ValueError("input contains NaN/Inf")
    return result


class Transform:
    def __init__(self, d, kind, seed):
        self.kind = kind
        self.d = d
        self.m = d if kind == "dense_orthogonal" else 1 << (d - 1).bit_length()
        rng = NP.random.default_rng(seed)
        if kind == "dense_orthogonal":
            from scipy.linalg import qr
            gaussian = rng.standard_normal((d, d), dtype=NP.float32)
            orthogonal, upper = qr(gaussian, mode="economic", overwrite_a=True,
                                   check_finite=False)
            signs = NP.where(NP.diag(upper) >= 0, NP.float32(1), NP.float32(-1))
            orthogonal *= signs[None, :]
            self.matrix = NP.ascontiguousarray(orthogonal)
            self.signs = None
        else:
            self.matrix = None
            self.signs = (2 * rng.integers(0, 2, size=self.m, dtype=NP.int8) - 1)

    def project(self, x):
        x = finite_batch(x)
        if x.shape[1] != self.d:
            raise ValueError("input dimension mismatch")
        output = NP.empty((len(x), self.m), dtype=NP.float32)
        if self.kind == "dense_orthogonal":
            NATIVE.fq_dense(x.ctypes.data_as(FLOAT_POINTER), self.matrix.ctypes.data_as(FLOAT_POINTER),
                            output.ctypes.data_as(FLOAT_POINTER), len(x), self.d, WORKERS)
        else:
            NATIVE.fq_hadamard(x.ctypes.data_as(FLOAT_POINTER), self.signs.ctypes.data_as(INT8_POINTER),
                               output.ctypes.data_as(FLOAT_POINTER), len(x), self.d, self.m, WORKERS)
        return output

    def save(self, directory):
        if getattr(self, "cache_parameter_path", None):
            (directory / self.cache_parameter_path.name).symlink_to(self.cache_parameter_path)
            return
        if self.matrix is not None:
            NP.save(directory / "transform_matrix.npy", self.matrix)
        else:
            NP.save(directory / "transform_signs.npy", self.signs)


def prepared_transform(config, task):
    """Quality runs may share immutable matrices; cost runs always generate anew."""
    cache = config.get("transform_cache_dir") if config["mode"] == "quality" else None
    if not cache:
        start = time.perf_counter()
        transform = Transform(task["dimension"], task["transform"], task["seed"])
        elapsed = time.perf_counter() - start
        return transform, {"reused": False, "generation_seconds": elapsed, "load_seconds": 0.0,
                           "original_generation_seconds": elapsed}
    import scipy
    key = {"version": 1, "dimension": task["dimension"], "transform": task["transform"],
           "seed": task["seed"], "numpy": NP.__version__, "scipy": scipy.__version__,
           "construction": "float32_Gaussian_scipy_QR_column_signs_or_int8_sign_normalized_FWHT"}
    digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
    directory = absolute(cache) / digest
    manifest = directory / "manifest.json"
    if directory.exists():
        if not manifest.exists():
            raise FileExistsError("Incomplete transform cache; inspect before replacing: " + str(directory))
        metadata = json.loads(manifest.read_text())
        if metadata["key"] != key:
            raise ValueError("Transform cache provenance mismatch")
        start = time.perf_counter()
        transform = object.__new__(Transform)
        transform.d, transform.m, transform.kind = task["dimension"], task["output_dimension"], task["transform"]
        transform.matrix = transform.signs = None
        parameter_path = directory / metadata["parameter_file"]
        values = NP.load(parameter_path, mmap_mode="r", allow_pickle=False)
        expected_shape = (transform.d, transform.d) if transform.kind == "dense_orthogonal" else (transform.m,)
        expected_dtype = NP.dtype("float32") if transform.kind == "dense_orthogonal" else NP.dtype("int8")
        if values.shape != expected_shape or values.dtype != expected_dtype:
            raise ValueError("Cached transform shape/dtype mismatch")
        if transform.kind == "dense_orthogonal":
            transform.matrix = values
        else:
            transform.signs = values
        transform.cache_parameter_path = parameter_path
        return transform, {"reused": True, "cache_path": str(parameter_path), "generation_seconds": 0.0,
                           "load_seconds": time.perf_counter() - start,
                           "original_generation_seconds": metadata["generation_seconds"]}
    directory.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    transform = Transform(task["dimension"], task["transform"], task["seed"])
    elapsed = time.perf_counter() - start
    transform.save(directory)
    name = "transform_matrix.npy" if transform.matrix is not None else "transform_signs.npy"
    manifest.write_text(json.dumps({"key": key, "parameter_file": name, "generation_seconds": elapsed}, indent=2))
    transform.cache_parameter_path = directory / name
    return transform, {"reused": False, "cache_path": str(directory / name), "generation_seconds": elapsed,
                       "load_seconds": 0.0, "original_generation_seconds": elapsed}


def pack_codes(codes, bits):
    n, m = codes.shape
    group = 8 // bits
    columns = (m + group - 1) // group
    padded = NP.zeros((n, columns * group), dtype=NP.uint8)
    padded[:, :m] = codes
    packed = NP.zeros((n, columns), dtype=NP.uint8)
    for lane in range(group):
        packed |= padded[:, lane::group] << (lane * bits)
    return packed


def unpack_codes(packed, bits, m):
    group = 8 // bits
    unpacked = NP.empty((len(packed), packed.shape[1] * group), dtype=NP.uint8)
    for lane in range(group):
        unpacked[:, lane::group] = (packed >> (lane * bits)) & ((1 << bits) - 1)
    return unpacked[:, :m]


class Encoder:
    def __init__(self, transform, bits, tail_fraction):
        self.transform = transform
        self.bits = bits
        self.levels = 1 << bits
        self.tail = tail_fraction
        self.width = None
        self.offset = None

    def fit(self, fit_vectors, batch_rows):
        # Only the explicit fit subset is materialized, never the full database.
        projected = NP.empty((len(fit_vectors), self.transform.m), dtype=NP.float32)
        for begin in range(0, len(fit_vectors), batch_rows):
            projected[begin:begin + batch_rows] = self.transform.project(fit_vectors[begin:begin + batch_rows])
        # Match the C++ floor(p*n) order statistic, not NumPy's interpolated quantile.
        indices = NP.clip(NP.floor(NP.array([self.tail / 2, 1 - self.tail / 2])
                                   * len(projected)).astype(int), 0, len(projected) - 1)
        selected = NP.partition(projected, indices, axis=0)
        lower, upper = selected[indices]
        width = float(NP.max(upper - lower)) / self.levels
        if not math.isfinite(width) or width <= 0:
            raise ValueError("nonpositive fitted range; use nondegenerate fit data")
        self.width = width
        self.offset = (-(lower + upper) / 2).astype(NP.float32)

    def encode(self, x):
        t0 = time.perf_counter()
        projected = self.transform.project(x)
        t1 = time.perf_counter()
        values = (projected + self.offset) / self.width + self.levels / 2
        raw = NP.floor(values)
        clipped = int(NP.count_nonzero((raw < 0) | (raw >= self.levels)))
        codes = NP.clip(raw, 0, self.levels - 1).astype(NP.uint8)
        t2 = time.perf_counter()
        packed = pack_codes(codes, self.bits)
        t3 = time.perf_counter()
        return packed, {"projection_seconds": t1 - t0,
                        "quantization_seconds": t2 - t1,
                        "packing_seconds": t3 - t2,
                        "clipped_coordinates": clipped,
                        "coordinates": int(codes.size)}


def encode_batches(encoder, batches, output, n_rows, result):
    width = (encoder.transform.m * encoder.bits + 7) // 8
    storage = NP.memmap(output, dtype=NP.uint8, mode="w+", shape=(n_rows, width))
    totals = {key: 0.0 for key in ("projection_seconds", "quantization_seconds", "packing_seconds")}
    totals.update({"clipped_coordinates": 0, "coordinates": 0,
                   "input_read_or_generation_seconds": 0.0, "write_flush_seconds": 0.0})
    start = time.perf_counter()
    iterator = iter(batches)
    position = 0
    while True:
        before = time.perf_counter()
        try:
            batch = next(iterator)
        except StopIteration:
            break
        totals["input_read_or_generation_seconds"] += time.perf_counter() - before
        packed, timing = encoder.encode(batch)
        for key, value in timing.items():
            totals[key] += value
        before = time.perf_counter()
        storage[position:position + len(batch)] = packed
        totals["write_flush_seconds"] += time.perf_counter() - before
        position += len(batch)
    before = time.perf_counter()
    storage.flush()
    totals["write_flush_seconds"] += time.perf_counter() - before
    if position != n_rows:
        raise ValueError("base source row count mismatch")
    totals["wall_seconds_including_read_write"] = time.perf_counter() - start
    totals["encode_seconds"] = sum(totals[key] for key in ("projection_seconds", "quantization_seconds", "packing_seconds"))
    totals["clipped_fraction"] = totals["clipped_coordinates"] / totals["coordinates"]
    totals["packed_file_bytes"] = int(storage.nbytes)
    result["base_encoding"] = totals
    result["rss_peak_after_base_bytes"] = rss_bytes()
    return storage


def batches_real(source, rows):
    for start in range(0, len(source), rows):
        # Copy forces data read inside the documented input-read time.
        yield finite_batch(source[start:start + rows]).copy()


def batches_synthetic(n, d, rows, seed):
    rng = NP.random.default_rng(seed)
    for start in range(0, n, rows):
        yield rng.standard_normal((min(rows, n - start), d), dtype=NP.float32)


def select_top(distances, ids, k):
    """Deterministic distance/id ordering, including score ties at the boundary."""
    if ids.ndim == 1:
        ids = NP.broadcast_to(ids, distances.shape)
    selected_d, selected_i = [], []
    for row_d, row_i in zip(distances, ids):
        order = NP.lexsort((row_i, row_d))[:k]
        selected_d.append(row_d[order])
        selected_i.append(row_i[order])
    return NP.stack(selected_d), NP.stack(selected_i)


def streamed_top(query, sources, k, direct_differences=False):
    """Float64 L2 reference with disk read/scoring/selection reported separately."""
    best_d = NP.empty((len(query), 0), dtype=NP.float64)
    best_i = NP.empty((len(query), 0), dtype=NP.int64)
    query = query.astype(NP.float64)
    query_norm = NP.sum(query * query, axis=1)[:, None]
    times = {"read_decode_seconds": 0.0, "score_seconds": 0.0, "select_seconds": 0.0}
    iterator = iter(sources)
    while True:
        begin = time.perf_counter()
        try:
            offset, block = next(iterator)
        except StopIteration:
            break
        block = block.astype(NP.float64)
        times["read_decode_seconds"] += time.perf_counter() - begin
        begin = time.perf_counter()
        if direct_differences:
            # Avoid catastrophic cancellation for nearby vectors with a large
            # common offset. One query at a time bounds the temporary memory.
            distances = NP.empty((len(query), len(block)), dtype=NP.float64)
            for qi, vector in enumerate(query):
                delta = block - vector
                distances[qi] = NP.einsum("ij,ij->i", delta, delta)
        else:
            # Packed integer codes are small: these float64 integer operations
            # are exact throughout the configured dimensions/bit budgets.
            distances = NP.maximum(query_norm + NP.sum(block * block, axis=1)[None, :] - 2 * query @ block.T, 0)
        times["score_seconds"] += time.perf_counter() - begin
        begin = time.perf_counter()
        ids = NP.arange(offset, offset + len(block), dtype=NP.int64)
        small_d, small_i = select_top(distances, ids, min(k, len(block)))
        best_d, best_i = select_top(NP.concatenate((best_d, small_d), axis=1),
                                   NP.concatenate((best_i, small_i), axis=1),
                                   min(k, best_d.shape[1] + small_d.shape[1]))
        times["select_seconds"] += time.perf_counter() - begin
    return best_d, best_i, times


def recall(found, expected, k):
    return float(NP.mean([len(set(a[:k].tolist()) & set(b[:k].tolist())) / k
                          for a, b in zip(found, expected)]))


def exact_truth_cached(config, task, base, queries):
    """Share exact neighbors only for identical files, active prefix and k."""
    if not 1 <= config["recall_k"] <= len(base):
        raise ValueError("Invalid recall k for active base")
    key = {"version": 1, "metric": "direct_float64_l2_distance_then_id",
           "base_rows": len(base), "query_rows": len(queries), "dimension": base.shape[1],
           "k": config["recall_k"], "files": {}}
    for name in ("base_fbin", "query_fbin"):
        path = absolute(task["dataset"][name])
        stat = path.stat()
        key["files"][name] = {"path": str(path), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
    cache_root = absolute(config.get("ground_truth_cache_dir", "../results/dimension_ground_truth"))
    cache_root.mkdir(parents=True, exist_ok=True)
    metadata_path = cache_root / (digest + ".json")
    array_path = cache_root / (digest + ".npy")
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text())
        if metadata["key"] != key:
            raise ValueError("Ground-truth cache metadata mismatch")
        truth = NP.load(array_path, mmap_mode="r", allow_pickle=False)
        if truth.shape != (len(queries), config["recall_k"]) or NP.any((truth < 0) | (truth >= len(base))):
            raise ValueError("Invalid cached ground-truth shape or row IDs")
        return truth, {"reused": True, "cache_path": str(array_path), "key": key,
                       "construction_seconds_this_run": 0.0,
                       "original_construction_seconds": metadata["construction_seconds"]}
    if array_path.exists():
        raise FileExistsError("Incomplete ground-truth cache; inspect before replacing: " + str(array_path))
    started = time.perf_counter()
    truth = NP.empty((len(queries), config["recall_k"]), dtype=NP.int64)
    for begin in range(0, len(queries), config["quality_query_batch_rows"]):
        q = finite_batch(queries[begin:begin + config["quality_query_batch_rows"]])
        def blocks():
            for start in range(0, len(base), config["base_batch_rows"]):
                yield start, finite_batch(base[start:start + config["base_batch_rows"]])
        _, truth[begin:begin + len(q)], _ = streamed_top(q, blocks(), config["recall_k"], direct_differences=True)
    elapsed = time.perf_counter() - started
    # New cache publication is exclusive; the scheduler must run tasks serially.
    with array_path.open("xb") as stream:
        NP.save(stream, truth, allow_pickle=False)
    with metadata_path.open("x") as stream:
        json.dump({"key": key, "construction_seconds": elapsed}, stream, indent=2)
    return truth, {"reused": False, "cache_path": str(array_path), "key": key,
                   "construction_seconds_this_run": elapsed,
                   "original_construction_seconds": elapsed}


def quality_scan(config, encoder, base, queries, packed_base, directory, truth):
    k = config["recall_k"]
    refinement = min(config["refinement_candidates"], len(base))
    if refinement < k or len(base) < k:
        raise ValueError("not enough candidates for requested recall k")
    batch_size = config["quality_query_batch_rows"]
    base_size = config["base_batch_rows"]
    rows = []
    for begin in range(0, len(queries), batch_size):
        q = finite_batch(queries[begin:begin + batch_size]).copy()
        exact = truth[begin:begin + len(q)]
        t0 = time.perf_counter()
        packed_query, encoding = encoder.encode(q)
        qcode = unpack_codes(packed_query, encoder.bits, encoder.transform.m)
        query_encoding_wall = time.perf_counter() - t0
        def code_blocks():
            for start in range(0, len(base), base_size):
                yield start, unpack_codes(packed_base[start:start + base_size], encoder.bits, encoder.transform.m)
        t0 = time.perf_counter()
        _, approximate, scoring = streamed_top(qcode, code_blocks(), refinement)
        scan_wall = time.perf_counter() - t0
        t0 = time.perf_counter()
        refined = []
        for vector, candidates in zip(q, approximate):
            original = NP.asarray(base[candidates], dtype=NP.float64)
            distances = NP.sum((original - vector.astype(NP.float64)) ** 2, axis=1)
            _, ids = select_top(distances[None, :], candidates, k)
            refined.append(ids[0])
        refined = NP.stack(refined)
        refine_wall = time.perf_counter() - t0
        row = {"query_begin": begin, "queries": len(q),
               "recall_at_k": recall(approximate, exact, k),
               "refined_recall_at_k": recall(refined, exact, k),
               "query_encoding_seconds": query_encoding_wall,
               "packed_scan_wall_seconds": scan_wall,
               "refinement_seconds": refine_wall,
               "pipeline_no_refinement_seconds": query_encoding_wall + scan_wall,
               "pipeline_refined_seconds": query_encoding_wall + scan_wall + refine_wall}
        row.update({"scan_" + key: value for key, value in scoring.items()})
        rows.append(row)
        NP.savez(directory / f"neighbors_{begin:06d}.npz", exact=exact, compressed=approximate, refined=refined)
    with (directory / "quality_batches.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    total = sum(row["queries"] for row in rows)
    summary = {"recall_k": k, "refinement_candidates": refinement, "queries": total,
               "recall_at_k": sum(row["queries"] * row["recall_at_k"] for row in rows) / total,
               "refined_recall_at_k": sum(row["queries"] * row["refined_recall_at_k"] for row in rows) / total}
    for key in rows[0]:
        if key.endswith("seconds"):
            summary[key] = sum(row[key] for row in rows)
    summary["python_reference_qps_no_refinement"] = total / summary["pipeline_no_refinement_seconds"]
    summary["python_reference_qps_refined"] = total / summary["pipeline_refined_seconds"]
    return summary


def run_one(config, task, directory):
    global NP, NATIVE, WORKERS, FLOAT_POINTER, INT8_POINTER
    import numpy as np
    import scipy
    NP = np
    import ctypes
    native_path = HERE / "libprojection80.so"
    validation = json.loads((HERE / "native_validation.json").read_text())
    if validation["status"] != "PASSED" or hashlib.sha256(native_path.read_bytes()).hexdigest() != validation["library_sha256"]:
        raise ValueError("Native projection validation/identity mismatch")
    NATIVE = ctypes.CDLL(str(native_path))
    FLOAT_POINTER = ctypes.POINTER(ctypes.c_float)
    INT8_POINTER = ctypes.POINTER(ctypes.c_int8)
    WORKERS = config["projection_threads"]
    NATIVE.fq_dense.argtypes = [FLOAT_POINTER, FLOAT_POINTER, FLOAT_POINTER, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    NATIVE.fq_dense.restype = None
    NATIVE.fq_hadamard.argtypes = [FLOAT_POINTER, INT8_POINTER, FLOAT_POINTER, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    NATIVE.fq_hadamard.restype = None
    from threadpoolctl import threadpool_info
    directory.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    result = {"task": task, "status": "running", "config": config,
              "quantile_rule": "floor(p*n), clipped to [0,n-1]; total tail_fraction split equally",
              "implementation": "Compiled OpenMP row-parallel dense/FWHT projection; SciPy QR, NumPy quantization/packing; no ANN query QPS",
              "projection_threads": WORKERS,
              "projection_worker_policy": "min(batch_rows, projection_threads); single-vector latency intentionally uses one row worker",
              "native_validation": validation,
              "qr_thread_note": "NumPy/SciPy and native row-parallel projection have separate thread settings. The actual BLAS threadpool info is recorded.",
              "python": sys.version, "numpy": np.__version__, "scipy": scipy.__version__, "platform": platform.platform(),
              "threadpool_info": threadpool_info(),
              "rss_note": "process high-water RSS, including mapped input/code pages; stages are cumulative",
              "input_timing_note": "query timing excludes source fbin read; input vectors are resident; base read/write is separated"}
    d, m = task["dimension"], task["output_dimension"]
    if config["mode"] == "quality":
        if task["dataset"].get("status") == "blocked":
            raise ValueError(task["dataset"].get("reason", "dataset is blocked"))
        source = task["dataset"]
        base = open_fbin(source["base_fbin"])
        queries = open_fbin(source["query_fbin"])
        if any(x.shape[1] != d for x in (base, queries)):
            raise ValueError("real data dimension differs from config; no padding/truncation of source data")
        if len(queries) < config["minimum_test_queries"]:
            raise ValueError("too few test queries for this protocol")
        original_base_rows = len(base)
        active_base_rows = source.get("base_rows_limit", config.get("base_rows_limit", 100000))
        if active_base_rows < 1 or active_base_rows > original_base_rows:
            raise ValueError(f"active base requires {active_base_rows} rows but prepared file has {original_base_rows}; set an explicit per-dataset base_rows_limit, never silently clamp")
        base = base[:active_base_rows]
        fit_source = config.get("fit_source", "active_base_sample")
        fit_seed = config.get("fit_seed", 20261106)
        file_keys = ["base_fbin", "query_fbin"]
        if fit_source == "active_base_sample":
            # Draw only after restricting the active database. A full-database
            # fit file must not leak vectors outside this experiment's prefix.
            fit_ids = np.sort(np.random.default_rng(fit_seed).choice(
                len(base), size=min(config["fit_rows"], len(base)), replace=False))
            fit = finite_batch(base[fit_ids]).copy()
            np.save(directory / "fit_active_base_row_ids.npy", fit_ids)
            result["fit_provenance"] = {"source": "active_base_sample", "seed": fit_seed,
                                        "active_base_rows": len(base),
                                        "row_ids_file": "fit_active_base_row_ids.npy"}
        else:
            if not source.get("external_training_pool_description"):
                raise ValueError("external_training_pool requires explicit provenance and split description")
            external = open_fbin(source["fit_fbin"])
            if external.shape[1] != d:
                raise ValueError("external training pool dimension mismatch")
            fit_ids = np.sort(np.random.default_rng(fit_seed).choice(
                len(external), size=min(config["fit_rows"], len(external)), replace=False))
            fit = finite_batch(external[fit_ids]).copy()
            np.save(directory / "fit_external_pool_row_ids.npy", fit_ids)
            file_keys.append("fit_fbin")
            result["fit_provenance"] = {"source": "external_training_pool", "seed": fit_seed,
                                        "description": source["external_training_pool_description"],
                                        "row_ids_file": "fit_external_pool_row_ids.npy"}
        result["original_base_file_rows"] = original_base_rows
        result["base_selection"] = "prefix of prepared base; exact ground truth recomputed on this active prefix"
        base_iterator = batches_real(base, config["base_batch_rows"])
        base_count = len(base)
        result["source_files"] = {key: {"path": str(absolute(source[key])),
                                       "size_bytes": absolute(source[key]).stat().st_size,
                                       "mtime_ns": absolute(source[key]).stat().st_mtime_ns}
                                  for key in file_keys}
    elif config.get("cost_source"):
        source = config["cost_source"]
        base_file = open_fbin(source["base_fbin"])
        query_file = open_fbin(source["query_fbin"])
        if any(x.shape[1] != source["dimension"] for x in (base_file, query_file)):
            raise ValueError("real cost source dimension changed")
        if len(base_file) < config["base_rows"] or len(query_file) < config["query_rows"]:
            raise ValueError("real cost source has too few rows; no silent clamping")
        source_files = {}
        for key in ("base_fbin", "query_fbin"):
            path = absolute(source[key])
            stat = path.stat()
            expected = source.get("file_identity", {}).get(key, {})
            if (stat.st_size != expected.get("size_bytes", stat.st_size)
                    or stat.st_mtime_ns != expected.get("mtime_ns", stat.st_mtime_ns)):
                raise ValueError("real cost source identity changed: " + str(path))
            source_files[key] = {"path": str(path), **expected,
                                 "size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}
        provenance = {}
        if "split_manifest" in source:
            manifest = absolute(source["split_manifest"])
            provenance = {"split_manifest": str(manifest),
                          "split_manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest()}
        result["cost_input_provenance"] = {
            "source_id": source["id"], "source_dimension": source["dimension"],
            "coordinate_selection": "prefix [0,d) of the prepared dataset",
            "normalization": "none", "source_files": source_files,
            **provenance}
        # The same rows, coordinates and fit IDs are used across both transforms
        # and every projection seed. Materialization is outside projection timing.
        base = base_file[:config["base_rows"], :d]
        queries = finite_batch(query_file[:config["query_rows"], :d]).copy()
        fit_ids = np.sort(np.random.default_rng(config["fit_seed"]).choice(
            len(base), size=config["fit_rows"], replace=False))
        fit = finite_batch(base[fit_ids]).copy()
        np.save(directory / "fit_active_base_row_ids.npy", fit_ids)
        result["fit_provenance"] = {"source": "active_cost_base_sample",
                                    "seed": config["fit_seed"],
                                    "row_ids_file": "fit_active_base_row_ids.npy"}
        base_count = len(base)
        base_iterator = batches_real(base, config["base_batch_rows"])
    else:
        fit = np.random.default_rng(config["data_seed"]).standard_normal((config["fit_rows"], d), dtype=np.float32)
        queries = np.random.default_rng(config["data_seed"] + 1).standard_normal((config["query_rows"], d), dtype=np.float32)
        base_count = config["base_rows"]
        base_iterator = batches_synthetic(base_count, d, config["base_batch_rows"], config["data_seed"] + 2)
        base = None
    result.update({"base_rows": base_count, "fit_rows": len(fit), "query_rows": len(queries),
                   "padding_ratio": m / d, "original_fp32_bytes_per_vector": 4 * d})
    transform, result["transform_preparation"] = prepared_transform(config, task)
    result["matrix_or_sign_generation_seconds"] = result["transform_preparation"]["generation_seconds"]
    result["threadpool_info_after_transform"] = threadpool_info()
    result["rss_peak_after_transform_bytes"] = rss_bytes()
    t0 = time.perf_counter()
    transform.save(directory)
    result["transform_write_seconds"] = time.perf_counter() - t0
    encoder = Encoder(transform, config["bits"], config["tail_fraction"])
    t0 = time.perf_counter()
    encoder.fit(fit, config["base_batch_rows"])
    result["fit_seconds_including_fit_projection"] = time.perf_counter() - t0
    result["rss_peak_after_fit_bytes"] = rss_bytes()
    np.save(directory / "offset.npy", encoder.offset)
    result["bucket_width"] = encoder.width
    result["offset_bytes"] = int(encoder.offset.nbytes)
    result["scalar_width_bytes"] = 8
    del fit
    packed_base = encode_batches(encoder, base_iterator, directory / "base_codes.u8", base_count, result)
    # Retain every measured call; there is no hidden discarded warm-up.
    query_subset = finite_batch(queries[:config["query_rows"]]).copy()
    singles = []
    for repeat in range(config["timing_repeats"]):
        for index in range(min(config["single_query_samples"], len(query_subset))):
            t0 = time.perf_counter()
            _, detail = encoder.encode(query_subset[index:index + 1])
            singles.append({"repeat": repeat, "query_index": index,
                            "wall_seconds": time.perf_counter() - t0, **detail})
    with (directory / "single_query_encoding.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(singles[0]))
        writer.writeheader()
        writer.writerows(singles)
    result["single_query_seconds_median"] = float(np.median([x["wall_seconds"] for x in singles]))
    result["single_query_seconds_p95"] = float(np.quantile([x["wall_seconds"] for x in singles], 0.95))
    batch_timings = []
    batch_components = []
    for repeat in range(config["timing_repeats"]):
        components = {key: 0.0 for key in ("projection_seconds", "quantization_seconds", "packing_seconds")}
        t0 = time.perf_counter()
        for begin in range(0, len(query_subset), config["query_batch_rows"]):
            _, detail = encoder.encode(query_subset[begin:begin + config["query_batch_rows"]])
            for key in components:
                components[key] += detail[key]
        batch_timings.append(time.perf_counter() - t0)
        batch_components.append({"repeat": repeat, **components})
    result["batch_query_encoding_seconds"] = batch_timings
    result["batch_query_encoding_components"] = batch_components
    result["batch_query_encoding_rows"] = len(query_subset)
    result["rss_peak_after_query_encoding_bytes"] = rss_bytes()
    if config["mode"] == "quality":
        truth, result["ground_truth"] = exact_truth_cached(config, task, base, queries)
        result["quality"] = quality_scan(config, encoder, base, queries, packed_base, directory, truth)
    else:
        result["quality"] = None
        result["quality_note"] = "cost only; no ground truth, search, refinement or accuracy claim"
    result["rss_peak_bytes"] = rss_bytes()
    result["total_worker_wall_seconds"] = time.perf_counter() - started
    result["status"] = "completed"
    (directory / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(HERE / "synthetic_cost.json"))
    parser.add_argument("--execute", action="store_true", help="explicitly run requested experiment tasks")
    parser.add_argument("--run-id", action="append", default=[], help="select exact run IDs from printed plan")
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    args = parser.parse_args()
    config_path = Path(args.config).resolve()
    config = read_config(config_path)
    tasks = make_tasks(config)
    if args.run_id:
        missing = set(args.run_id) - {task["run_id"] for task in tasks}
        if missing:
            parser.error("unknown run IDs: " + ", ".join(sorted(missing)))
        tasks = [task for task in tasks if task["run_id"] in args.run_id]
    if not args.execute:
        print(json.dumps({"mode": "PLAN_ONLY", "config": str(config_path), "tasks": tasks,
                          "note": "No data read, allocations, numerical imports or experiments performed. Dense QR memory is an estimate, not a measured result."}, indent=2))
        return
    if not config.get("execution_enabled", False):
        parser.error("Set execution_enabled to true in the configuration to run the selected tasks.")
    if args.worker:
        task = next((t for t in tasks if t["run_id"] == args.worker), None)
        if task is None:
            parser.error("unknown worker run ID")
        run_one(config, task, absolute(config["output_dir"]) / task["run_id"])
        return
    blocked = [t for t in tasks if t["status"] == "blocked"]
    if blocked:
        parser.error("selected tasks include blocked datasets; select a prepared --run-id explicitly")
    output = absolute(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    # Separate processes isolate high-water RSS and import-time BLAS settings.
    env = dict(os.environ)
    threads = str(config["blas_threads"])
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[key] = threads
    for task in tasks:
        with (output / (task["run_id"] + ".log")).open("x", encoding="utf-8") as log:
            subprocess.run([sys.executable, str(Path(__file__).resolve()), "--config", str(config_path),
                            "--execute", "--worker", task["run_id"]], env=env,
                           stdout=log, stderr=subprocess.STDOUT, check=True)


if __name__ == "__main__":
    main()
