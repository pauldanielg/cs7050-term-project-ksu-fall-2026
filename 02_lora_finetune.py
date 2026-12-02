"""
STARTER B -- LoRA fine-tuning

Trains low-rank adapters on the same base model, then scores it on the same
held-out slice as the baseline so the comparison is honest.

    python 02_lora_finetune.py --netid YOURNETID --epochs 2 --rank 16

Roughly 30-70 minutes on one GPU for 4k examples at rank 16. Start with
--train-n 500 --epochs 1 to confirm the pipeline runs before committing to a
real run; a failed 60-minute job that nobody was watching is a wasted GPU
hour and it shows up on the cluster utilization dashboard.

WHAT TO VARY (this is where the actual project work is)
  rank / alpha         capacity of the adapter
  target_modules       attention only vs attention + MLP
  train-n              learning curve -- how much data do you actually need?
  learning rate        the usual suspect when loss goes flat or explodes

Log every configuration you try. A table of five configurations with their
scores is worth far more than one lucky run.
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


def to_training_text(example, tok):
    msgs = build_messages(example) + [
        {"role": "assistant", "content": example["answer"]}]
    return {"text": tok.apply_chat_template(msgs, tokenize=False)}


def train_lora(args):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import (AutoModelForCausalLM, AutoTokenizer,
                              DataCollatorForLanguageModeling, Trainer,
                              TrainingArguments)

    train_ds, eval_ds = load_splits(train_n=args.train_n, eval_n=args.n)

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map="cuda")
    model.config.use_cache = False

    lora = LoraConfig(
        r=args.rank,
        lora_alpha=args.alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=args.target_modules.split(","),
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    tokenized = (train_ds
                 .map(lambda ex: to_training_text(ex, tok))
                 .map(lambda b: tok(b["text"], truncation=True, max_length=768),
                      batched=True,
                      remove_columns=train_ds.column_names + ["text"]))

    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=args.output_dir,
            num_train_epochs=args.epochs,
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum,
            learning_rate=args.lr,
            lr_scheduler_type="cosine",
            warmup_ratio=0.03,
            bf16=True,
            logging_steps=20,
            save_strategy="epoch",
            save_total_limit=1,
            report_to="none",
        ),
        train_dataset=tokenized,
        data_collator=DataCollatorForLanguageModeling(tok, mlm=False),
    )
    result = trainer.train()
    model.save_pretrained(Path(args.output_dir) / "adapter")
    tok.save_pretrained(Path(args.output_dir) / "adapter")

    metrics = evaluate(model, tok, eval_ds, args.batch_size)
    return {
        "train_loss": result.training_loss,
        "eval": metrics,
        "trainable_params": sum(
            p.numel() for p in model.parameters() if p.requires_grad),
    }


def evaluate(model, tok, eval_ds, batch_size):
    import torch
    model.eval()
    tok.padding_side = "left"
    preds, golds = [], []
    for start in range(0, len(eval_ds), batch_size):
        chunk = eval_ds.select(range(start, min(start + batch_size, len(eval_ds))))
        texts = [tok.apply_chat_template(build_messages(ex), tokenize=False,
                                         add_generation_prompt=True)
                 for ex in chunk]
        enc = tok(texts, return_tensors="pt", padding=True,
                  truncation=True, max_length=1024).to(model.device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=128, do_sample=False,
                                 pad_token_id=tok.pad_token_id)
        trimmed = out[:, enc["input_ids"].shape[1]:]
        preds.extend(normalize_sql(t) for t in
                     tok.batch_decode(trimmed, skip_special_tokens=True))
        golds.extend(chunk["answer"])
        print(f"  eval: {len(preds)}/{len(eval_ds)}", end="\r", flush=True)
    metrics = score(preds, golds)
    report("LoRA fine-tuned", metrics)
    return metrics


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--netid", required=True)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--target-modules", default="q_proj,k_proj,v_proj,o_proj")
    ap.add_argument("--train-n", type=int, default=4000)
    ap.add_argument("--n", type=int, default=500, help="eval examples")
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--output-dir", default="out_lora")
    ap.add_argument("--out", default="results_lora.json")
    args = ap.parse_args()

    label = f"lora-r{args.rank}-{args.epochs}ep"
    with record_run(label, netid=args.netid,
                    notes=f"train_n={args.train_n} lr={args.lr} "
                          f"targets={args.target_modules}"):
        results = train_lora(args)

    results["config"] = vars(args)
    Path(args.out).write_text(json.dumps(results, indent=2, default=str))
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
