"""
Shared plumbing for the CS 7050 starter projects.

Task: natural-language question + CREATE TABLE schema  ->  SQL query.
Dataset: b-mc2/sql-create-context (open, ~78k examples, no access request).

Both starters import from here so the prompting baseline and the fine-tuned
model are scored the exact same way. Do not change the metric functions
without saying so in your report -- your numbers stop being comparable to
everyone else's.
"""

from __future__ import annotations

import re

from datasets import load_dataset

DATASET = "b-mc2/sql-create-context"
DEFAULT_MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"

SYSTEM = (
    "You translate questions into a single SQLite query. "
    "Output only the SQL. No explanation, no markdown fences."
)

PROMPT = """Schema:
{context}

Question: {question}

SQL:"""


def load_splits(train_n: int = 4000, eval_n: int = 500, seed: int = 7050):
    """Deterministic train/eval slices. Everyone uses seed 7050 for eval."""
    ds = load_dataset(DATASET, split="train").shuffle(seed=seed)
    return ds.select(range(train_n)), ds.select(range(train_n, train_n + eval_n))


def build_messages(example: dict) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": PROMPT.format(
            context=example["context"], question=example["question"])},
    ]


# --------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------

_WS = re.compile(r"\s+")
_FENCE = re.compile(r"^```(?:sql)?|```$", re.MULTILINE)


def normalize_sql(sql: str) -> str:
    """Loose canonical form: strip fences, collapse space, lowercase, drop ;"""
    sql = _FENCE.sub("", sql or "")
    sql = sql.split("\n\n")[0]                 # first statement block only
    sql = _WS.sub(" ", sql).strip().rstrip(";").strip()
    return sql.lower()


def exact_match(pred: str, gold: str) -> bool:
    return normalize_sql(pred) == normalize_sql(gold)


def component_match(pred: str, gold: str) -> dict:
    """Partial credit: did we get the right tables, columns, and clauses?

    Cruder than execution accuracy but needs no live database, so it runs
    anywhere. If you want execution accuracy, build SQLite tables from the
    CREATE statements in `context` and compare result sets -- that is a
    reasonable extension and worth mentioning in your report.
    """
    p, g = normalize_sql(pred), normalize_sql(gold)
    clauses = ["select", "from", "where", "group by", "order by",
               "having", "join", "limit", "count(", "avg(", "sum("]
    return {
        "exact": p == g,
        "token_f1": _token_f1(p, g),
        "clause_agreement": sum(
            (c in p) == (c in g) for c in clauses) / len(clauses),
    }


def _token_f1(pred: str, gold: str) -> float:
    pt, gt = pred.split(), gold.split()
    if not pt or not gt:
        return 0.0
    overlap = 0
    pool = list(gt)
    for tok in pt:
        if tok in pool:
            pool.remove(tok)
            overlap += 1
    if overlap == 0:
        return 0.0
    precision, recall = overlap / len(pt), overlap / len(gt)
    return 2 * precision * recall / (precision + recall)


def score(predictions: list[str], golds: list[str]) -> dict:
    per = [component_match(p, g) for p, g in zip(predictions, golds)]
    n = max(len(per), 1)
    return {
        "n": len(per),
        "exact_match": sum(m["exact"] for m in per) / n,
        "token_f1": sum(m["token_f1"] for m in per) / n,
        "clause_agreement": sum(m["clause_agreement"] for m in per) / n,
    }


def report(name: str, metrics: dict) -> None:
    print(f"\n--- {name} (n={metrics['n']}) ---")
    print(f"  exact match       {metrics['exact_match']:.3f}")
    print(f"  token F1          {metrics['token_f1']:.3f}")
    print(f"  clause agreement  {metrics['clause_agreement']:.3f}")
