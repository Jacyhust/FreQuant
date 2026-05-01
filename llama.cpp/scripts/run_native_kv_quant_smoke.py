"""
Drive llama.cpp's llama-cli on the same 20 NIAH tasks used by exp_cpu_kv_smoke_v2.py,
varying KV cache type (-ctk/-ctv) to compare native llama.cpp KV quantization
against the bf16 baseline.

This is a comparison harness — it does not yet implement the TurboQuant ggml type.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import string
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import random


REPO_ROOT = Path("/home/xizhao/ANNS/vldb2027_may")
LLAMA_CLI = REPO_ROOT / "codes" / "llama.cpp" / "build" / "bin" / "llama-cli"
LLAMA_PERPLEXITY = REPO_ROOT / "codes" / "llama.cpp" / "build" / "bin" / "llama-perplexity"
DEFAULT_MODEL = REPO_ROOT / "codes" / "llama.cpp" / "models" / "llama31-8b-instruct-bf16.gguf"
RESULTS_DIR = REPO_ROOT / "codes" / "llama.cpp" / "results"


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
]


def build_niah_tasks(num_tasks: int, sentences_per_context: int, seed: int):
    rng = random.Random(seed)
    tasks = []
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


def normalize_answer(text: str) -> str:
    def _articles(v): return re.sub(r"\b(a|an|the)\b", " ", v)
    def _punct(v): return "".join(ch for ch in v if ch not in string.punctuation)
    return " ".join(_articles(_punct(text.lower())).split())


def f1_score(pred: str, gt: str) -> float:
    p = normalize_answer(pred).split()
    g = normalize_answer(gt).split()
    common = Counter(p) & Counter(g)
    n = sum(common.values())
    if n == 0:
        return 0.0
    pr = n / len(p) if p else 0.0
    rc = n / len(g) if g else 0.0
    return 2 * pr * rc / (pr + rc) if (pr + rc) > 0 else 0.0


def exact_match(pred: str, gt: str) -> float:
    return 1.0 if normalize_answer(gt) in normalize_answer(pred) else 0.0


def llama3_chat_prompt(task: dict) -> str:
    sys_msg = "You are a concise assistant. Answer only from the provided context."
    user_msg = (
        f"Context:\n{task['context']}\n\n"
        f"Question: {task['question']}\n"
        "Answer concisely using the context."
    )
    return (
        "<|begin_of_text|>"
        "<|start_header_id|>system<|end_header_id|>\n\n"
        f"{sys_msg}<|eot_id|>"
        "<|start_header_id|>user<|end_header_id|>\n\n"
        f"{user_msg}<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n\n"
    )


def run_one(model: Path, prompt: str, n_predict: int, threads: int,
            ctk: str, ctv: str, ctx: int) -> dict:
    prompt_file = RESULTS_DIR / "_tmp_prompt.txt"
    prompt_file.write_text(prompt)
    cmd = [
        "setsid", "-w",
        str(LLAMA_CLI),
        "-m", str(model),
        "-f", str(prompt_file),
        "-n", str(n_predict),
        "-c", str(ctx),
        "-t", str(threads),
        "-tb", str(threads),
        "-ctk", ctk,
        "-ctv", ctv,
        "--temp", "0",
        "--single-turn",
        "--no-display-prompt",
    ]
    env = os.environ.copy()
    env.setdefault("OMP_NUM_THREADS", str(threads))
    env.setdefault("LLAMA_LOG_VERBOSITY", "0")
    start = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env,
                          timeout=900, stdin=subprocess.DEVNULL)
    elapsed = time.perf_counter() - start
    # llama-cli writes the echoed prompt + generation + perf banner to stdout
    # (when stdin is detached via setsid), and only the memory breakdown to stderr.
    raw = proc.stdout or ""
    raw = re.sub(r"\x1b\[[0-9;]*[mGKHJ]", "", raw)
    # Strip CR/backspace spinner artifacts.
    raw = re.sub(r"[\r\x08]", "", raw)
    # Cut everything from the perf banner onwards.
    prefix = re.split(r"\n\s*\[\s*Prompt:", raw, maxsplit=1)[0]
    # Take text AFTER the latest delimiter that marks end-of-prompt.
    # Long prompts get truncated by llama-cli display ending with "(truncated)".
    candidates = []
    for pat in [r"\(truncated\)", r"assistant<\|end_header_id\|>", r"<\|eot_id\|>"]:
        for m in re.finditer(pat, prefix):
            candidates.append(m.end())
    if candidates:
        tail = prefix[max(candidates):]
    else:
        tail = prefix
    response = tail.strip()
    response = re.sub(r"<\|eot_id\|>.*", "", response, flags=re.DOTALL).strip()
    return {
        "elapsed_sec": elapsed,
        "response": response,
        "stderr_tail": "\n".join(proc.stderr.splitlines()[-3:]) if proc.stderr else "",
    }


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--threads", type=int, default=64)
    p.add_argument("--num-tasks", type=int, default=20)
    p.add_argument("--sentences-per-context", type=int, default=24)
    p.add_argument("--n-predict", type=int, default=24)
    p.add_argument("--ctx", type=int, default=2048)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--kv-types", default="f16,q8_0,q4_0",
                   help="Comma-separated KV types. Use 'ctk:ctv' for asymmetric (e.g. 'tq4_0:f16').")
    p.add_argument("--output-json", type=Path,
                   default=RESULTS_DIR / "llamacpp_native_kv_quant_llama31_8b.json")
    return p.parse_args()


def main():
    args = parse_args()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    tasks = build_niah_tasks(args.num_tasks, args.sentences_per_context, args.seed)
    kv_types = [t.strip() for t in args.kv_types.split(",") if t.strip()]
    all_results = {
        "model": str(args.model),
        "threads": args.threads,
        "num_tasks": len(tasks),
        "ctx": args.ctx,
        "n_predict": args.n_predict,
        "kv_types": kv_types,
        "configs": {},
    }
    print(f"model={args.model.name} threads={args.threads} ctx={args.ctx} n_predict={args.n_predict} num_tasks={len(tasks)} kv_types={kv_types}")

    for kv in kv_types:
        print("\n" + "=" * 70)
        if ":" in kv:
            ctk, ctv = kv.split(":", 1)
        else:
            ctk = ctv = kv
        print(f"kv-cache type = {kv}  (ctk={ctk}, ctv={ctv})")
        per_task = []
        for task in tasks:
            prompt = llama3_chat_prompt(task)
            try:
                r = run_one(args.model, prompt, args.n_predict, args.threads, ctk, ctv, args.ctx)
            except subprocess.TimeoutExpired:
                r = {"elapsed_sec": 900.0, "response": "[TIMEOUT]", "stderr_tail": ""}
            f1 = f1_score(r["response"], task["answer"])
            em = exact_match(r["response"], task["answer"])
            per_task.append({
                "task": task["name"],
                "expected": task["answer"],
                "response": r["response"][:200],
                "elapsed_sec": r["elapsed_sec"],
                "f1": f1,
                "em": em,
            })
            print(f"  task={task['name']:<46s} f1={f1:.3f} em={em:.0f} elapsed={r['elapsed_sec']:.1f}s -> {r['response'][:80]!r}")

        avg_f1 = sum(t["f1"] for t in per_task) / len(per_task)
        avg_em = sum(t["em"] for t in per_task) / len(per_task)
        avg_t = sum(t["elapsed_sec"] for t in per_task) / len(per_task)
        print(f"  summary kv={kv}: avg_f1={avg_f1:.3f} avg_em={avg_em:.3f} avg_elapsed={avg_t:.1f}s")
        all_results["configs"][kv] = {
            "summary": {"avg_f1": avg_f1, "avg_em": avg_em, "avg_elapsed_sec": avg_t},
            "results": per_task,
        }

    args.output_json.write_text(json.dumps(all_results, indent=2))
    print(f"\nSaved: {args.output_json}")


if __name__ == "__main__":
    main()
