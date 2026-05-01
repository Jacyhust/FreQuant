"""
Sec 7.6 KV-cache quantizer comparison: PPL and NIAH-EM on Llama-3.1-8B.

Runs a SINGLE process, loads Llama-3.1-8B-Instruct once, and sweeps the
DynamicCache.update hook across:
    full_cache         (no quantization)
    int4               (per-vector symmetric int4)
    rabitq_4bit        (extended RaBitQ at B=4)
    turboquant_4bit    (TurboQuant Prod, eff=4 bits, n_outlier=4)
    frequant_4bit      (FreQuant at B=4, s=head_dim)

Reports for each:
    aggregate perplexity over the same 3 passages used by the v2 smoke harness,
    NIAH-20 EM and F1 on the same 20 needle tasks,
    wall-clock for both.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR.parent))
sys.path.insert(0, str(THIS_DIR))

from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

# Reuse all the heavy lifting from the v2 harness.
from exp_cpu_kv_smoke_v2 import (  # type: ignore
    PPL_PASSAGES,
    build_niah_tasks,
    build_prompt,
    compute_perplexity,
    f1_score,
    exact_match,
    run_task,
    summarize,
)
from kv_cache_quant import (
    apply_turboquant_to_kv_cache,
    remove_turboquant_from_kv_cache,
)
from kv_cache_quant_extra import (
    FreQuantKVCache,
    IntSymKVCache,
    RaBitQExtKVCache,
    apply_factory_to_kv_cache,
)


DEFAULT_MODEL = "NousResearch/Meta-Llama-3.1-8B-Instruct"
OUTPUT_DIR = Path(__file__).resolve().parent / "results"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model-name", default=DEFAULT_MODEL)
    p.add_argument("--threads", type=int, default=64)
    p.add_argument("--dtype", choices=["fp32", "bf16", "fp16"], default="bf16")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-tasks", type=int, default=20)
    p.add_argument("--sentences-per-context", type=int, default=24)
    p.add_argument("--max-prompt-tokens", type=int, default=2048)
    p.add_argument("--max-new-tokens", type=int, default=24)
    p.add_argument("--ppl-prefill", type=int, default=32)
    p.add_argument("--ppl-score-tokens", type=int, default=96)
    p.add_argument("--bits", type=int, default=4)
    p.add_argument("--methods", default="full,int4,rabitq,turboquant,frequant",
                   help="Comma list of methods to evaluate.")
    p.add_argument("--skip-niah", action="store_true",
                   help="Skip the NIAH-20 generation sweep (PPL only, much faster).")
    p.add_argument("--output-json", type=Path,
                   default=OUTPUT_DIR / "kv_quant_compare_llama31_8b.json")
    return p.parse_args()


def torch_dtype(name: str) -> torch.dtype:
    return {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[name]


def resolve_model_path(model_name: str) -> str:
    if os.path.isdir(model_name):
        return model_name
    try:
        return snapshot_download(model_name, local_files_only=True)
    except Exception:
        return model_name


def load_model(model_name: str, dtype: torch.dtype) -> tuple[Any, Any]:
    path = resolve_model_path(model_name)
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        path,
        dtype=dtype,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
        local_files_only=True,
        attn_implementation="eager",
    )
    model.to(torch.device("cpu"))
    model.eval()
    return tok, model


def install_quantizer(method: str, model, args) -> None:
    """Install the chosen DynamicCache hook (no-op for `full`)."""
    if method == "full":
        return
    if method == "turboquant":
        apply_turboquant_to_kv_cache(
            model,
            effective_bits=float(args.bits),
            n_outlier_channels=4,
            quantizer_type="prod",
            device=torch.device("cpu"),
            seed=args.seed,
        )
        return
    if method == "rabitq":
        def factory(head_dim: int, layer_idx: int, kv: str):
            return RaBitQExtKVCache(
                head_dim=head_dim, B=args.bits,
                seed=args.seed + 17 * layer_idx + (0 if kv == "k" else 1),
            )
        apply_factory_to_kv_cache(model, factory, label=f"rabitq_{args.bits}bit")
        return
    if method == "frequant":
        def factory(head_dim: int, layer_idx: int, kv: str):
            return FreQuantKVCache(
                head_dim=head_dim, B=args.bits,
                seed=args.seed + 19 * layer_idx + (0 if kv == "k" else 1),
            )
        apply_factory_to_kv_cache(model, factory, label=f"frequant_{args.bits}bit")
        return
    if method == "int4":
        def factory(head_dim: int, layer_idx: int, kv: str):
            return IntSymKVCache(head_dim=head_dim, B=args.bits)
        apply_factory_to_kv_cache(model, factory, label=f"int{args.bits}_sym")
        return
    raise ValueError(f"unknown method {method}")


def main() -> None:
    args = parse_args()
    torch.set_num_threads(args.threads)
    if hasattr(torch, "set_num_interop_threads"):
        torch.set_num_interop_threads(max(1, min(8, args.threads)))
    torch.manual_seed(args.seed)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    tasks = build_niah_tasks(args.num_tasks, args.sentences_per_context, args.seed)
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]

    out: dict[str, Any] = {
        "model_name": args.model_name,
        "device": "cpu",
        "dtype": args.dtype,
        "threads": args.threads,
        "ppl_prefill": args.ppl_prefill,
        "ppl_score_tokens": args.ppl_score_tokens,
        "bits": args.bits,
        "methods": methods,
        "configs": {},
    }
    print(f"model={args.model_name} dtype={args.dtype} threads={args.threads} "
          f"methods={methods} bits={args.bits}")

    dtype = torch_dtype(args.dtype)
    # Load the model ONCE — re-patching the DynamicCache hook between configs is cheap.
    print(f"\n[loading model] {args.model_name} dtype={args.dtype}", flush=True)
    load_start = time.perf_counter()
    tok, model = load_model(args.model_name, dtype)
    load_sec_once = time.perf_counter() - load_start
    print(f"  loaded in {load_sec_once:.1f}s", flush=True)

    # Install per-attention-module timing hooks so we can isolate the time
    # spent inside attention (which now includes per-call quantize_dequantize
    # for the rotated/quantized configs) from the rest of the forward pass.
    attn_time_state = {"total": 0.0, "count": 0}

    def _pre_hook(module, inputs):
        module._t0 = time.perf_counter()

    def _post_hook(module, inputs, output):
        attn_time_state["total"] += time.perf_counter() - module._t0
        attn_time_state["count"] += 1

    attn_modules = []
    for m in model.modules():
        cls = m.__class__.__name__
        if cls.endswith("Attention") and hasattr(m, "q_proj"):
            attn_modules.append(m)
            m.register_forward_pre_hook(_pre_hook)
            m.register_forward_hook(_post_hook)
    print(f"  instrumented {len(attn_modules)} attention modules for timing",
          flush=True)

    for method in methods:
        # Always start from a clean cache patch state.
        remove_turboquant_from_kv_cache()
        gc.collect()

        print(f"\n{'=' * 78}\nconfig={method}\n{'=' * 78}", flush=True)
        install_quantizer(method, model, args)
        load_sec = load_sec_once

        per_task = []
        if not args.skip_niah:
            for task in tasks:
                r = run_task(model, tok, task,
                             max_prompt_tokens=args.max_prompt_tokens,
                             max_new_tokens=args.max_new_tokens)
                per_task.append(r)
                print(f"  task={r['task']:<46s} f1={r['f1']:.3f} em={r['em']:.0f} "
                      f"elapsed={r['elapsed_sec']:.1f}s -> {r['response'][:80]!r}",
                      flush=True)

        attn_time_state["total"] = 0.0
        attn_time_state["count"] = 0
        ppl_block = compute_perplexity(
            model, tok, PPL_PASSAGES,
            prefill_tokens=args.ppl_prefill, score_tokens=args.ppl_score_tokens,
        )
        attn_total = attn_time_state["total"]
        attn_calls = attn_time_state["count"]
        summary = summarize(per_task) if per_task else {}
        print(f"  ppl={ppl_block['aggregate_perplexity']:.4f} "
              f"tokens={ppl_block['total_tokens']} elapsed={ppl_block['elapsed_sec']:.1f}s "
              f"attn_total={attn_total:.2f}s ({attn_calls} calls)",
              flush=True)
        if summary:
            print(f"  niah avg_f1={summary['avg_f1']:.3f} avg_em={summary['avg_em']:.3f}",
                  flush=True)
        out["configs"][method] = {
            "load_sec": load_sec,
            "ppl": ppl_block,
            "attn_time_sec": attn_total,
            "attn_call_count": attn_calls,
            "niah_summary": summary,
            "niah_per_task": per_task,
        }

        # Tear down the patch so the next config starts clean.
        remove_turboquant_from_kv_cache()
        gc.collect()

    args.output_json.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {args.output_json}")


if __name__ == "__main__":
    main()
