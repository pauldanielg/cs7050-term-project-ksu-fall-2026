"""Gold evaluation for the text-to-SQL pipeline. Put next to pipeline.py and gold.py.

In a notebook (one model at a time, free the GPU first):
    import importlib, evaluate; importlib.reload(evaluate)
    evaluate.validate_gold()              # step 0: check every gold query runs (no model needed)
    evaluate.run_generation(tag="v1")     # step 1: loads SQLCoder, saves after EVERY question
    evaluate.summarize(tag="v1")          # step 2: accuracy by tier, latency (no model needed)
    evaluate.failures(tag="v1")           # step 3: print wrong answers for failure analysis

Held-out set (gold_heldout.py) and older prompt versions:
    evaluate.validate_gold(which="heldout")
    evaluate.run_generation(tag="v2_heldout", which="heldout")
    evaluate.run_generation(tag="v1_heldout", which="heldout", notes=pipeline.SCHEMA_NOTES_V1)

Re-running run_generation skips questions already saved, so a disconnect loses nothing.
After changing the prompt, use a new tag (v2, v3...) to keep results from each version.
"""
import json, os, time

import pipeline
from gold import GOLD
try:
    from gold_heldout import HELDOUT
except ImportError:
    HELDOUT = []

RESULTS_DIR = os.path.expanduser("~/project/results")


def _set(which):
    return {"main": GOLD, "heldout": HELDOUT}[which]

def _path(tag):
    return os.path.join(RESULTS_DIR, f"eval_{tag}.jsonl")


# ---------- result comparison (execution accuracy) ----------
def _clean(v):
    if v is None or (isinstance(v, float) and v != v):
        return "NULL"
    try:                                  # numbers: 6 significant digits, ints and floats compare equal
        return f"{float(v):.6g}"
    except (TypeError, ValueError):
        return str(v)


def normalize(df):
    """Rows as sorted tuples; ignores column names and row order."""
    rows = [tuple(_clean(v) for v in r) for r in df.itertuples(index=False, name=None)]
    return sorted(rows)


def same_result(df_a, df_b):
    if df_a is None or df_b is None:
        return False
    return normalize(df_a) == normalize(df_b)


# ---------- step 0 ----------
def validate_gold(which="main"):
    con = pipeline.connect()
    for g in _set(which):
        df, err = pipeline.run_query(con, g["sql"])
        if err:
            print(f"[{g['id']:>2}] ERROR  {err.splitlines()[0]}")
        else:
            first = df.iloc[0].tolist() if len(df) else "EMPTY RESULT"
            print(f"[{g['id']:>2}] {len(df):>4} rows  first row: {str(first)[:90]}")


# ---------- step 1 ----------
def _done_ids(tag):
    if not os.path.exists(_path(tag)):
        return set()
    with open(_path(tag)) as f:
        return {json.loads(line)["id"] for line in f if line.strip()}


def _one(llm, con, schema, g):
    gold_df, gold_err = pipeline.run_query(con, g["sql"])
    sql1, s1 = pipeline.generate_sql(llm, g["question"], schema)
    df1, err1 = pipeline.run_query(con, sql1)
    rec = dict(id=g["id"], tier=g["tier"], question=g["question"], gold_sql=g["sql"], gold_err=gold_err,
               sql_first=sql1, err_first=err1, secs_first=round(s1, 2),
               correct_first=same_result(df1, gold_df))
    sql_f, df_f, err_f, secs = sql1, df1, err1, s1
    if err1:                              # same retry rule as pipeline.generate_sql_with_retry
        fix_q = (f"{g['question']}\n-- The previous query failed: {sql1}\n"
                 f"-- Error: {' '.join(err1.splitlines()[:3])}\n-- Write a corrected query.")
        sql_f, s2 = pipeline.generate_sql(llm, fix_q, schema)
        df_f, err_f = pipeline.run_query(con, sql_f)
        secs = s1 + s2
    rec.update(retried=bool(err1), sql_final=sql_f, err_final=err_f, secs_total=round(secs, 2),
               correct_final=same_result(df_f, gold_df))
    return rec


def run_generation(tag="v1", n=None, which="main", notes=None):
    """which: 'main' (gold.py) or 'heldout' (gold_heldout.py). notes: prompt notes text (default pipeline.SCHEMA_NOTES)."""
    os.makedirs(RESULTS_DIR, exist_ok=True)
    con = pipeline.connect()
    schema = pipeline.get_schema(con) + (pipeline.SCHEMA_NOTES if notes is None else notes)
    done = _done_ids(tag)
    todo = [g for g in _set(which) if g["id"] not in done]
    if n:
        todo = todo[:n]
    if not todo:
        print("Nothing left to run for tag", tag)
        return
    llm = pipeline.load_model(pipeline.SQL_MODEL)
    try:
        llm("SELECT 1", max_tokens=1)     # warm-up so the first question's latency is not inflated
        for g in todo:
            rec = _one(llm, con, schema, g)
            with open(_path(tag), "a") as f:
                f.write(json.dumps(rec) + "\n")
            flag = "OK " if rec["correct_final"] else "BAD"
            print(f"[{g['id']:>2}] {flag} first={rec['correct_first']} retried={rec['retried']} {rec['secs_total']}s")
    finally:
        llm.close()                       # always release the GPU, even after an error
    print("Done. Now free the model in your notebook (del llm / restart kernel) before loading Gemma.")


# ---------- steps 2 and 3 ----------
def load_results(tag="v1"):
    import pandas as pd
    with open(_path(tag)) as f:
        return pd.DataFrame([json.loads(line) for line in f if line.strip()])


def summarize(tag="v1"):
    df = load_results(tag)
    df["exec_error_first"] = df["err_first"].notna()
    cols = dict(n=("id", "count"), first_try=("correct_first", "mean"), after_retry=("correct_final", "mean"),
                exec_error_rate=("exec_error_first", "mean"), avg_secs=("secs_total", "mean"))
    by_tier = df.groupby("tier").agg(**cols).round(3)
    overall = df.agg({"correct_first": "mean", "correct_final": "mean",
                      "exec_error_first": "mean", "secs_total": "mean"}).round(3)
    print(by_tier, "\n\nOverall:\n", overall, f"\n\nQuestions evaluated: {len(df)}")
    by_tier.to_csv(os.path.join(RESULTS_DIR, f"summary_{tag}.csv"))
    return df


def failures(tag="v1"):
    df = load_results(tag)
    for _, r in df[~df["correct_final"]].iterrows():
        print(f"--- [{r['id']}] {r['tier']}: {r['question']}")
        print("GOLD :", r["gold_sql"])
        print("MODEL:", r["sql_final"])
        print("ERROR:", (r["err_final"] or "ran, but result differs").splitlines()[0], "\n")
