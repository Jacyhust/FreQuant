"""
Lightweight CPU smoke test for TurboQuant KV cache quantization.

Runs a small HuggingFace causal LM on CPU and compares full-cache generation
against TurboQuant KV-cache perturbation on a few short prompts.

This is a smoke path only: it focuses on output drift and runtime on CPU.
The current TurboQuant hook quantizes and dequantizes on write, so it does not
physically compress the stored cache in memory.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import string
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from kv_cache_quant import apply_turboquant_to_kv_cache, remove_turboquant_from_kv_cache


DEFAULT_MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
OUTPUT_DIR = Path(__file__).resolve().parent / "results"
DEFAULT_OUTPUT_JSON = OUTPUT_DIR / "cpu_kv_smoke_qwen2_5_0_5b.json"


def build_tasks() -> list[dict[str, str]]:
    filler = (
        "The archive contains routine notes about infrastructure updates,"
        " travel reimbursements, project scheduling, and weekly administrative"
        " summaries that are not directly relevant to the final answer. "
    )
    long_context = filler * 120 + (
        "The operations handbook states one critical fact: the backup verification"
        " phrase is red maple lantern. This phrase should be remembered exactly. "
    ) + filler * 120
    return [
        {
            "name": "short_fact",
            "context": (
                "The Great Wall of China is a series of fortifications built across the northern"
                " borders of historical Chinese states. The wall spans approximately 21,196 kilometers."
            ),
            "question": "How long is the Great Wall of China?",
            "answer": "approximately 21,196 kilometers",
        },
        {
            "name": "medium_retrieval",
            "context": long_context,
            "question": "What is the backup verification phrase in the operations handbook?",
            "answer": "red maple lantern",
        },
    ]


def normalize_answer(text: str) -> str:
    def remove_articles(value: str) -> str:
        return re.sub(r"\b(a|an|the)\b", " ", value)

    def remove_punctuation(value: str) -> str:
        return "".join(ch for ch in value if ch not in string.punctuation)

    def whitespace_fix(value: str) -> str:
        return " ".join(value.split())

    return whitespace_fix(remove_articles(remove_punctuation(text.lower())))


def f1_score(prediction: str, ground_truth: str) -> float:
    prediction_tokens = normalize_answer(prediction).split()
    ground_truth_tokens = normalize_answer(ground_truth).split()
    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(prediction_tokens) if prediction_tokens else 0.0
    recall = num_same / len(ground_truth_tokens) if ground_truth_tokens else 0.0
    return (2.0 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0


def current_rss_mb() -> float:
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    return float(parts[1]) / 1024.0
    except OSError:
        pass
    return float("nan")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CPU smoke test for TurboQuant KV-cache impact.")
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--max-prompt-tokens", type=int, default=1536)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-json", type=Path, default=DEFAULT_OUTPUT_JSON)
    return parser.parse_args()


def build_prompt(tokenizer: AutoTokenizer, task: dict[str, str]) -> str:
    messages = [
        {
            "role": "system",
            "content": "You are a concise assistant. Answer only from the provided context.",
        },
        {
            "role": "user",
            "content": (
                f"Context:\n{task['context']}\n\n"
                f"Question: {task['question']}\n"
                "Answer concisely using the context."
            ),
        },
    ]
    if hasattr(tokenizer, "apply_chat_template"):
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return (
        "System: You are a concise assistant. Answer only from the provided context.\n"
        f"User: Context:\n{task['context']}\n\nQuestion: {task['question']}\n"
        "Answer concisely using the context.\nAssistant:"
    )


def load_model(model_name: str, use_turboquant: bool) -> tuple[AutoTokenizer, Any]:
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float32,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
        attn_implementation="eager" if use_turboquant else None,
    )
    model.to(torch.device("cpu"))
    model.eval()
    return tokenizer, model


def run_task(
    model: Any,
    tokenizer: AutoTokenizer,
    task: dict[str, str],
    max_prompt_tokens: int,
    max_new_tokens: int,
) -> dict[str, Any]:
    prompt = build_prompt(tokenizer, task)
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=max_prompt_tokens,
    )
    input_ids = inputs["input_ids"].to(model.device)
    prompt_tokens = int(input_ids.shape[1])

    start = time.perf_counter()
    with torch.no_grad():
        outputs = model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    elapsed_sec = time.perf_counter() - start

    generated_ids = outputs[0][prompt_tokens:]
    response = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
    response = re.sub(r"<think>.*?</think>", "", response, flags=re.DOTALL).strip()
    generated_tokens = int(generated_ids.shape[0])
    score = f1_score(response, task["answer"])

    return {
        "task": task["name"],
        "prompt_tokens": prompt_tokens,
        "generated_tokens": generated_tokens,
        "elapsed_sec": elapsed_sec,
        "tokens_per_sec": generated_tokens / elapsed_sec if elapsed_sec > 0 and generated_tokens > 0 else 0.0,
        "f1": score,
        "expected_answer": task["answer"],
        "response": response,
    }


def summarize(results: list[dict[str, Any]]) -> dict[str, float]:
    return {
        "avg_f1": float(np.mean([row["f1"] for row in results])) if results else 0.0,
        "avg_elapsed_sec": float(np.mean([row["elapsed_sec"] for row in results])) if results else 0.0,
        "avg_tokens_per_sec": float(np.mean([row["tokens_per_sec"] for row in results])) if results else 0.0,
    }


def main() -> None:
    args = parse_args()
    torch.set_num_threads(args.threads)
    if hasattr(torch, "set_num_interop_threads"):
        torch.set_num_interop_threads(max(1, min(4, args.threads)))
    torch.manual_seed(args.seed)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    tasks = build_tasks()
    configs = [
        {"name": "full_cache", "effective_bits": None},
        {"name": "turboquant_4bit", "effective_bits": 4.0},
        {"name": "turboquant_3.5bit", "effective_bits": 3.5},
    ]

    all_results: dict[str, Any] = {
        "model_name": args.model_name,
        "device": "cpu",
        "threads": args.threads,
        "max_prompt_tokens": args.max_prompt_tokens,
        "max_new_tokens": args.max_new_tokens,
        "tasks": [{"name": t["name"], "answer": t["answer"]} for t in tasks],
        "configs": {},
    }

    print("=" * 72)
    print("CPU TurboQuant KV-cache smoke")
    print("=" * 72)
    print(f"model={args.model_name} threads={args.threads} max_prompt_tokens={args.max_prompt_tokens} max_new_tokens={args.max_new_tokens}")

    for config in configs:
        remove_turboquant_from_kv_cache()
        gc.collect()

        use_turboquant = config["effective_bits"] is not None
        print("\n" + "-" * 72)
        print(f"config={config['name']}")
        tokenizer, model = load_model(args.model_name, use_turboquant=use_turboquant)
        rss_after_load = current_rss_mb()

        if use_turboquant:
            model = apply_turboquant_to_kv_cache(
                model,
                effective_bits=float(config["effective_bits"]),
                n_outlier_channels=32,
                quantizer_type="prod",
                device=torch.device("cpu"),
                seed=args.seed,
            )

        per_task_results = []
        for task in tasks:
            result = run_task(
                model,
                tokenizer,
                task,
                max_prompt_tokens=args.max_prompt_tokens,
                max_new_tokens=args.max_new_tokens,
            )
            per_task_results.append(result)
            print(
                f"  task={result['task']} prompt_tokens={result['prompt_tokens']} generated_tokens={result['generated_tokens']} "
                f"f1={result['f1']:.3f} elapsed={result['elapsed_sec']:.2f}s tok/s={result['tokens_per_sec']:.2f}"
            )
            print(f"    response={result['response'][:160]}")

        rss_after_generation = current_rss_mb()
        summary = summarize(per_task_results)
        all_results["configs"][config["name"]] = {
            "effective_bits": config["effective_bits"],
            "rss_mb_after_load": rss_after_load,
            "rss_mb_after_generation": rss_after_generation,
            "summary": summary,
            "results": per_task_results,
            "note": (
                "Current hook quantizes and dequantizes before writing KV cache, so this smoke measures generation drift and runtime overhead, not physical KV compression."
            ),
        }
        print(
            f"  summary avg_f1={summary['avg_f1']:.3f} avg_elapsed={summary['avg_elapsed_sec']:.2f}s "
            f"avg_tok/s={summary['avg_tokens_per_sec']:.2f} rss_after_load={rss_after_load:.1f}MB rss_after_generation={rss_after_generation:.1f}MB"
        )

        del model
        del tokenizer
        gc.collect()

    remove_turboquant_from_kv_cache()
    with args.output_json.open("w", encoding="utf-8") as handle:
        json.dump(all_results, handle, indent=2)
    print(f"\nSaved results to: {args.output_json}")


if __name__ == "__main__":
    main()