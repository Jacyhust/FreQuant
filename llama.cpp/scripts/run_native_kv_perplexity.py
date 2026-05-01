"""
Compare native llama.cpp KV-cache quantization on perplexity using llama-perplexity.

Runs the same model under several -ctk/-ctv settings on the same input text
(self-supplied filler passage) and parses the final "Final estimate: PPL = ..."
line from each run.

Use this to produce a number directly comparable to the transformers v2
PPL numbers (full=9.85, 8bit=9.81, 4bit=10.88 on Llama-3.1-8B).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path("/home/xizhao/ANNS/vldb2027_may")
LLAMA_PERPLEXITY = REPO_ROOT / "codes" / "llama.cpp" / "build" / "bin" / "llama-perplexity"
DEFAULT_MODEL = REPO_ROOT / "codes" / "llama.cpp" / "models" / "llama31-8b-instruct-bf16.gguf"
RESULTS_DIR = REPO_ROOT / "codes" / "llama.cpp" / "results"


def build_text(num_repeats: int, seed: int) -> str:
    # Reuse the FILLER_SENTENCES from the smoke harness so the test corpus is
    # identical in spirit to the v2 PPL inputs.
    sys.path.insert(0, str(REPO_ROOT / "codes" / "llama.cpp" / "scripts"))
    from run_native_kv_quant_smoke import FILLER_SENTENCES  # type: ignore

    import random
    rng = random.Random(seed)
    pool = list(FILLER_SENTENCES)
    out = []
    for _ in range(num_repeats):
        rng.shuffle(pool)
        out.extend(pool)
    return " ".join(out) + "\n"


def parse_ppl(stdout: str, stderr: str) -> float | None:
    raw = (stdout or "") + "\n" + (stderr or "")
    # llama-perplexity prints e.g. "Final estimate: PPL = 9.8531 +/- 0.05123"
    m = re.search(r"Final estimate:\s*PPL\s*=\s*([0-9]+\.[0-9]+)", raw)
    if m:
        return float(m.group(1))
    # Fallback: last "[N]X.XXXX," running estimate.
    matches = re.findall(r"\[\s*\d+\s*\]\s*([0-9]+\.[0-9]+)", raw)
    if matches:
        return float(matches[-1])
    return None


def run_one(model: Path, text_file: Path, ctk: str, ctv: str,
            ctx: int, threads: int, chunks: int) -> dict:
    cmd = [
        "setsid", "-w",
        str(LLAMA_PERPLEXITY),
        "-m", str(model),
        "-f", str(text_file),
        "-c", str(ctx),
        "-t", str(threads), "-tb", str(threads),
        "-ctk", ctk, "-ctv", ctv,
        "--chunks", str(chunks),
    ]
    env = os.environ.copy()
    env.setdefault("OMP_NUM_THREADS", str(threads))
    start = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env,
                          timeout=3600, stdin=subprocess.DEVNULL)
    elapsed = time.perf_counter() - start
    ppl = parse_ppl(proc.stdout, proc.stderr)
    return {
        "ctk": ctk, "ctv": ctv,
        "elapsed_sec": elapsed,
        "perplexity": ppl,
        "stdout_tail": "\n".join(proc.stdout.splitlines()[-6:]),
        "stderr_tail": "\n".join(proc.stderr.splitlines()[-6:]),
        "returncode": proc.returncode,
    }


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--threads", type=int, default=64)
    p.add_argument("--ctx", type=int, default=512)
    p.add_argument("--chunks", type=int, default=8)
    p.add_argument("--repeats", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--kv-types", default="f16,q8_0,q4_0")
    p.add_argument("--output-json", type=Path,
                   default=RESULTS_DIR / "llamacpp_native_kv_perplexity_llama31_8b.json")
    return p.parse_args()


def main():
    args = parse_args()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    text = build_text(args.repeats, args.seed)
    text_file = RESULTS_DIR / "_tmp_ppl_text.txt"
    text_file.write_text(text)
    print(f"text bytes={len(text)} ctx={args.ctx} chunks={args.chunks} threads={args.threads}")

    results = []
    for kv in [s.strip() for s in args.kv_types.split(",") if s.strip()]:
        if ":" in kv:
            ctk, ctv = kv.split(":", 1)
        else:
            ctk = ctv = kv
        print(f"\n=== kv-cache type = {kv}  (ctk={ctk}, ctv={ctv}) ===", flush=True)
        r = run_one(args.model, text_file, ctk, ctv,
                    ctx=args.ctx, threads=args.threads, chunks=args.chunks)
        r["kv_label"] = kv
        print(f"  ppl={r['perplexity']} elapsed={r['elapsed_sec']:.1f}s rc={r['returncode']}")
        if r["perplexity"] is None:
            print("  stdout_tail:", r["stdout_tail"])
            print("  stderr_tail:", r["stderr_tail"])
        results.append(r)

    out = {
        "model": str(args.model.name),
        "ctx": args.ctx, "chunks": args.chunks, "threads": args.threads,
        "repeats": args.repeats, "seed": args.seed,
        "results": results,
    }
    args.output_json.write_text(json.dumps(out, indent=2))
    print(f"\nSaved: {args.output_json}")


if __name__ == "__main__":
    main()
