"""
CPU smoke v2 for TurboQuant KV cache.

Improvements over v1:
- Default model is Qwen/Qwen2.5-7B-Instruct (fits in CPU RAM with bf16).
- Configurable --n-outlier-channels (default 4) and --bits-list (default "8,4").
- 20+ NIAH-style synthetic tasks (configurable).
- Reports F1 plus per-config perplexity over fixed held-out passages, where the
  KV cache is built incrementally (use_cache=True) so quantization noise
  accumulates across positions.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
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
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

from kv_cache_quant import apply_turboquant_to_kv_cache, remove_turboquant_from_kv_cache


DEFAULT_MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"
OUTPUT_DIR = Path(__file__).resolve().parent / "results"
DEFAULT_OUTPUT_JSON = OUTPUT_DIR / "cpu_kv_smoke_v2_qwen2_5_7b.json"


FILLER_SENTENCES = [
    "The procurement department circulated the revised vendor onboarding checklist to all program managers earlier this quarter.",
    "Logistics summarized the warehouse rotation schedule, noting that no inventory adjustments were required this cycle.",
    "Travel reimbursements for the spring conference were processed in two batches and reconciled against the master ledger.",
    "Compliance reminded staff that quarterly access reviews must be completed before the start of the audit window.",
    "The facilities team published a maintenance advisory describing scheduled HVAC servicing across the north annex.",
    "Marketing communications shared a routine update on social media performance, highlighting steady engagement metrics.",
    "Finance distributed the standard monthly variance report along with explanatory notes for the operating committee.",
    "IT operations reported that the latest patch cycle completed without incident across the production fleet.",
    "Human resources reiterated the annual training requirements for managers preparing year-end performance reviews.",
    "The benefits office summarized open enrollment statistics and noted that participation matched prior-year baselines.",
    "Internal communications reposted the standing reminder about confidentiality obligations during external meetings.",
    "Project management published an unchanged status update for the long-running infrastructure modernization initiative.",
    "Records management noted routine retention policy enforcement on archived correspondence from previous fiscal years.",
    "The travel desk reminded staff to file expense pre-approvals at least ten business days before any planned trip.",
    "Vendor management circulated the standard quarterly performance scorecards with no exception flags raised this period.",
    "Real estate operations confirmed that lease renewal discussions for the regional offices remained on the original timeline.",
]

NEEDLES = [
    ("verification phrase", "violet harbor compass"),
    ("backup token", "amber falcon 7421"),
    ("emergency contact code", "lima november delta 88"),
    ("storage vault keyword", "quiet meridian"),
    ("staging password fragment", "graphite oak 2294"),
    ("incident reference name", "project crimson kettle"),
    ("network failover phrase", "sapphire ridge anchor"),
    ("audit handoff sentence", "the cedar lantern is closed"),
    ("on-call rotation cipher", "indigo wren 5510"),
    ("data export keyword", "harvest meadow brass"),
    ("training portal slogan", "northwind ledger spark"),
    ("device pairing code", "sienna chord 314"),
    ("recovery checklist motto", "polar finch ribbon"),
    ("quarterly retreat slogan", "marble basin echo"),
    ("conference room reservation code", "cobalt swallow 9027"),
    ("library archive callsign", "umber falcon notebook"),
    ("fleet dispatch keyword", "verdant compass 1782"),
    ("badge replacement phrase", "tangerine mariner steel"),
    ("after-hours hotline word", "saffron juniper relay"),
    ("evacuation rendezvous phrase", "the silver tide rises north"),
    ("payroll override code", "lattice owl 4063"),
    ("media embargo phrase", "the granite hour is set"),
    ("research lab access motto", "quartz heron beacon"),
    ("shipping manifest hint", "auburn pelican 5081"),
]


def build_niah_tasks(num_tasks: int, sentences_per_context: int, seed: int) -> list[dict[str, str]]:
    rng = random.Random(seed)
    tasks: list[dict[str, str]] = []
    for i in range(num_tasks):
        label, needle = NEEDLES[i % len(NEEDLES)]
        filler_pool = list(FILLER_SENTENCES)
        rng.shuffle(filler_pool)
        chosen = [filler_pool[j % len(filler_pool)] for j in range(sentences_per_context)]
        insert_pos = rng.randint(sentences_per_context // 4, max(1, 3 * sentences_per_context // 4))
        needle_sentence = (
            f"For internal record only, the {label} is \"{needle}\" and should be reproduced exactly when requested."
        )
        chosen.insert(insert_pos, needle_sentence)
        context = " ".join(chosen)
        question = f"What is the {label} stated in the context? Reply with only the exact phrase."
        tasks.append(
            {
                "name": f"niah_{i:02d}_{label.replace(' ', '_')}",
                "context": context,
                "question": question,
                "answer": needle,
            }
        )
    return tasks


PPL_PASSAGES = [
    (
        "Coastal navigation in the early modern period relied on a combination of celestial observation, dead reckoning, "
        "and locally maintained pilot books. Mariners measured the altitude of the sun at noon with a cross-staff or "
        "later a backstaff, recorded the result in a logbook, and combined it with elapsed time on a chosen course to "
        "estimate latitude and approximate longitude. Pilot books, often updated through generations of practical "
        "experience, described coastal landmarks, tidal patterns, and recommended anchorages for harbours along well "
        "travelled trade routes. The interaction between formal mathematical training and accumulated craft knowledge "
        "shaped the development of professional navigation through the seventeenth and eighteenth centuries."
    ),
    (
        "Modern relational database systems combine declarative query languages with carefully engineered execution "
        "engines that optimise for both throughput and latency. A query optimiser examines the algebraic representation "
        "of an incoming statement, considers alternative join orders and index access paths, and chooses a plan whose "
        "estimated cost is minimal under the available statistics. Execution engines then materialise the chosen plan "
        "as a pipeline of operators, often using vectorised processing and just in time compilation to amortise the "
        "overhead of interpretation. Concurrency control, recovery, and storage layout all interact with the optimiser "
        "to determine the observed performance of a workload."
    ),
    (
        "The cultivation of olive trees has shaped the agricultural landscape of the Mediterranean basin for millennia. "
        "Farmers select cultivars suited to local soil and climate, prune the trees to encourage an open canopy, and "
        "manage irrigation carefully because olives tolerate drought yet respond strongly to supplemental water during "
        "fruit development. Harvesting techniques range from hand picking and combing to mechanical shakers, with the "
        "choice influenced by tree age, terrain, and the intended product. Once the fruit reaches the mill, the speed "
        "of crushing and the temperature of malaxation directly affect the chemical profile of the resulting oil and "
        "thus its sensory character."
    ),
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


def exact_match(prediction: str, ground_truth: str) -> float:
    return 1.0 if normalize_answer(ground_truth) in normalize_answer(prediction) else 0.0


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
    parser = argparse.ArgumentParser(description="CPU smoke v2 for TurboQuant KV-cache.")
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--threads", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=24)
    parser.add_argument("--max-prompt-tokens", type=int, default=2048)
    parser.add_argument("--num-tasks", type=int, default=20)
    parser.add_argument("--sentences-per-context", type=int, default=24)
    parser.add_argument("--n-outlier-channels", type=int, default=4)
    parser.add_argument("--bits-list", default="8,4", help="Comma-separated TurboQuant effective bits list")
    parser.add_argument("--ppl-prefill", type=int, default=32)
    parser.add_argument("--ppl-score-tokens", type=int, default=96)
    parser.add_argument("--dtype", choices=["fp32", "bf16", "fp16"], default="bf16")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-full-cache", action="store_true")
    parser.add_argument("--output-json", type=Path, default=DEFAULT_OUTPUT_JSON)
    return parser.parse_args()


def torch_dtype(name: str) -> torch.dtype:
    return {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[name]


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


def resolve_model_path(model_name: str) -> str:
    if os.path.isdir(model_name):
        return model_name
    try:
        return snapshot_download(model_name, local_files_only=True)
    except Exception:
        return model_name


def load_model(model_name: str, dtype: torch.dtype, use_turboquant: bool) -> tuple[AutoTokenizer, Any]:
    model_path = resolve_model_path(model_name)
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True,
        local_files_only=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    kwargs = dict(
        dtype=dtype,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
        local_files_only=True,
    )
    if use_turboquant:
        kwargs["attn_implementation"] = "eager"

    model = AutoModelForCausalLM.from_pretrained(model_path, **kwargs)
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
    f1 = f1_score(response, task["answer"])
    em = exact_match(response, task["answer"])

    return {
        "task": task["name"],
        "prompt_tokens": prompt_tokens,
        "generated_tokens": generated_tokens,
        "elapsed_sec": elapsed_sec,
        "tokens_per_sec": generated_tokens / elapsed_sec if elapsed_sec > 0 and generated_tokens > 0 else 0.0,
        "f1": f1,
        "em": em,
        "expected_answer": task["answer"],
        "response": response,
    }


def compute_perplexity(
    model: Any,
    tokenizer: AutoTokenizer,
    passages: list[str],
    prefill_tokens: int,
    score_tokens: int,
) -> dict[str, Any]:
    """
    For each passage:
      1. Encode passage to ids.
      2. Prefill the first `prefill_tokens` ids in a single forward (use_cache=True).
      3. Score the next `score_tokens` ids one at a time, feeding each token via
         use_cache=True so the KV cache (potentially quantized) is reused.
    Reports per-passage NLL and an aggregate perplexity.
    """
    device = model.device
    per_passage = []
    total_nll = 0.0
    total_tokens = 0
    elapsed = 0.0

    for passage in passages:
        ids = tokenizer(passage, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
        if ids.numel() < prefill_tokens + 4:
            continue
        score_n = min(score_tokens, ids.numel() - prefill_tokens - 1)
        prefill_ids = ids[:prefill_tokens].unsqueeze(0).to(device)

        start = time.perf_counter()
        with torch.no_grad():
            out = model(prefill_ids, use_cache=True)
        past = out.past_key_values
        last_logits = out.logits[0, -1, :].float()

        nll_sum = 0.0
        n = 0
        for i in range(score_n):
            target = int(ids[prefill_tokens + i].item())
            log_probs = torch.log_softmax(last_logits, dim=-1)
            nll_sum += float(-log_probs[target].item())
            n += 1
            next_input = ids[prefill_tokens + i].view(1, 1).to(device)
            with torch.no_grad():
                out = model(next_input, past_key_values=past, use_cache=True)
            past = out.past_key_values
            last_logits = out.logits[0, -1, :].float()
        elapsed += time.perf_counter() - start

        per_passage.append(
            {
                "tokens_scored": n,
                "nll_sum": nll_sum,
                "perplexity": float(np.exp(nll_sum / n)) if n > 0 else float("nan"),
            }
        )
        total_nll += nll_sum
        total_tokens += n

    aggregate_ppl = float(np.exp(total_nll / total_tokens)) if total_tokens > 0 else float("nan")
    return {
        "per_passage": per_passage,
        "aggregate_perplexity": aggregate_ppl,
        "total_tokens": total_tokens,
        "elapsed_sec": elapsed,
    }


def summarize(results: list[dict[str, Any]]) -> dict[str, float]:
    if not results:
        return {"avg_f1": 0.0, "avg_em": 0.0, "avg_elapsed_sec": 0.0, "avg_tokens_per_sec": 0.0}
    return {
        "avg_f1": float(np.mean([row["f1"] for row in results])),
        "avg_em": float(np.mean([row["em"] for row in results])),
        "avg_elapsed_sec": float(np.mean([row["elapsed_sec"] for row in results])),
        "avg_tokens_per_sec": float(np.mean([row["tokens_per_sec"] for row in results])),
    }


def parse_bits(value: str) -> list[float]:
    return [float(x) for x in value.split(",") if x.strip()]


def main() -> None:
    args = parse_args()
    torch.set_num_threads(args.threads)
    if hasattr(torch, "set_num_interop_threads"):
        torch.set_num_interop_threads(max(1, min(8, args.threads)))
    torch.manual_seed(args.seed)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    tasks = build_niah_tasks(args.num_tasks, args.sentences_per_context, args.seed)
    bits_list = parse_bits(args.bits_list)
    configs = [] if args.skip_full_cache else [{"name": "full_cache", "effective_bits": None}]
    for b in bits_list:
        label = f"turboquant_{int(b)}bit" if float(b).is_integer() else f"turboquant_{b}bit"
        configs.append({"name": label, "effective_bits": b})

    all_results: dict[str, Any] = {
        "model_name": args.model_name,
        "device": "cpu",
        "dtype": args.dtype,
        "threads": args.threads,
        "max_prompt_tokens": args.max_prompt_tokens,
        "max_new_tokens": args.max_new_tokens,
        "n_outlier_channels": args.n_outlier_channels,
        "num_tasks": len(tasks),
        "tasks": [{"name": t["name"], "answer": t["answer"]} for t in tasks],
        "ppl_prefill": args.ppl_prefill,
        "ppl_score_tokens": args.ppl_score_tokens,
        "configs": {},
    }

    print("=" * 78)
    print("CPU TurboQuant KV-cache smoke v2")
    print("=" * 78)
    print(
        f"model={args.model_name} dtype={args.dtype} threads={args.threads} "
        f"max_prompt_tokens={args.max_prompt_tokens} max_new_tokens={args.max_new_tokens} "
        f"num_tasks={len(tasks)} n_outlier={args.n_outlier_channels} bits={bits_list}"
    )

    dtype = torch_dtype(args.dtype)
    for config in configs:
        remove_turboquant_from_kv_cache()
        gc.collect()

        use_turboquant = config["effective_bits"] is not None
        print("\n" + "-" * 78)
        print(f"config={config['name']}")
        load_start = time.perf_counter()
        tokenizer, model = load_model(args.model_name, dtype=dtype, use_turboquant=use_turboquant)
        load_sec = time.perf_counter() - load_start
        rss_after_load = current_rss_mb()
        print(f"  loaded in {load_sec:.1f}s, rss={rss_after_load:.1f}MB")

        if use_turboquant:
            model = apply_turboquant_to_kv_cache(
                model,
                effective_bits=float(config["effective_bits"]),
                n_outlier_channels=args.n_outlier_channels,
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
                f"  task={result['task']} prompt_tokens={result['prompt_tokens']} "
                f"f1={result['f1']:.3f} em={result['em']:.0f} elapsed={result['elapsed_sec']:.2f}s "
                f"tok/s={result['tokens_per_sec']:.2f}"
            )
            print(f"    expected={result['expected_answer']!r}")
            print(f"    response={result['response'][:160]!r}")

        ppl_block = compute_perplexity(
            model, tokenizer, PPL_PASSAGES,
            prefill_tokens=args.ppl_prefill, score_tokens=args.ppl_score_tokens,
        )
        rss_after_generation = current_rss_mb()
        summary = summarize(per_task_results)
        print(
            f"  summary avg_f1={summary['avg_f1']:.3f} avg_em={summary['avg_em']:.3f} "
            f"avg_elapsed={summary['avg_elapsed_sec']:.2f}s avg_tok/s={summary['avg_tokens_per_sec']:.2f}"
        )
        print(
            f"  perplexity aggregate={ppl_block['aggregate_perplexity']:.3f} "
            f"total_tokens={ppl_block['total_tokens']} ppl_elapsed={ppl_block['elapsed_sec']:.1f}s"
        )

        all_results["configs"][config["name"]] = {
            "effective_bits": config["effective_bits"],
            "load_sec": load_sec,
            "rss_mb_after_load": rss_after_load,
            "rss_mb_after_generation": rss_after_generation,
            "summary": summary,
            "results": per_task_results,
            "perplexity": ppl_block,
            "note": (
                "Hook quantizes/dequantizes on KV-cache write, so this measures the impact of "
                "quantization noise on attention reads, not actual physical compression."
            ),
        }

        del model
        del tokenizer
        gc.collect()

    remove_turboquant_from_kv_cache()
    with args.output_json.open("w", encoding="utf-8") as handle:
        json.dump(all_results, handle, indent=2)
    print(f"\nSaved results to: {args.output_json}")


if __name__ == "__main__":
    main()
