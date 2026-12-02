"""
STARTER A -- prompting baseline (no training)

Establishes the number every other approach has to beat. Run this first.
Zero-shot, then few-shot, on the same 500 held-out examples.

    python 01_prompting_baseline.py --netid YOURNETID --n 500

Expect roughly 10-25 minutes on one GPU depending on card and batch size.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cs7050_receipt import record_run  # noqa: E402

from common import (DEFAULT_MODEL, build_messages, load_splits,  # noqa: E402
                    normalize_sql, report, score)


def few_shot_prefix(train_ds, k: int = 3) -> list[dict]:
    """A few solved examples, prepended to every prompt."""
    shots = []
    for ex in train_ds.select(range(k)):
        shots.extend([
            {"role": "user", "content":
             f"Schema:\n{ex['context']}\n\nQuestion: {ex['question']}\n\nSQL:"},
            {"role": "assistant", "content": ex["answer"]},
        ])
    return shots


def generate(model, tok, batch_messages, max_new_tokens=128):
    texts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
             for m in batch_messages]
    enc = tok(texts, return_tensors="pt", padding=True,
              truncation=True, max_length=1024).to(model.device)
    out = model.generate(**enc, max_new_tokens=max_new_tokens,
                         do_sample=False, pad_token_id=tok.pad_token_id)
    trimmed = out[:, enc["input_ids"].shape[1]:]
    return [normalize_sql(t) for t in
            tok.batch_decode(trimmed, skip_special_tokens=True)]


def run(model_id: str, n: int, batch_size: int, shots: int):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    train_ds, eval_ds = load_splits(eval_n=n)

    tok = AutoTokenizer.from_pretrained(model_id, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, device_map="cuda")
    model.eval()

    prefix = few_shot_prefix(train_ds, shots) if shots else []
    results = {}

    for label, pre in [("zero-shot", []), (f"{shots}-shot", prefix)]:
        if label != "zero-shot" and not pre:
            continue
        preds, golds = [], []
        for start in range(0, len(eval_ds), batch_size):
            chunk = eval_ds.select(
                range(start, min(start + batch_size, len(eval_ds))))
            batch = []
            for ex in chunk:
                msgs = build_messages(ex)
                batch.append([msgs[0]] + pre + msgs[1:])
            with __import__("torch").no_grad():
                preds.extend(generate(model, tok, batch))
            golds.extend(chunk["answer"])
            print(f"  {label}: {len(preds)}/{len(eval_ds)}", end="\r", flush=True)
        metrics = score(preds, golds)
        report(label, metrics)
        results[label] = metrics
        results[f"{label}_samples"] = [
            {"pred": p, "gold": g} for p, g in list(zip(preds, golds))[:10]]

    return results


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--netid", required=True)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--shots", type=int, default=3)
    ap.add_argument("--out", default="results_baseline.json")
    args = ap.parse_args()

    with record_run("prompting-baseline", netid=args.netid,
                    notes=f"{args.model} n={args.n} shots={args.shots}"):
        results = run(args.model, args.n, args.batch_size, args.shots)

    results["config"] = vars(args)
    Path(args.out).write_text(json.dumps(results, indent=2))
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
