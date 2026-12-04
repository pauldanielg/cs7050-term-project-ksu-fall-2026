import os, time
import pandas as pd
import pipeline, evaluate, gold

con = pipeline.connect()
G = {g["id"]: g for g in gold.GOLD}
BASE_IDS = [3, 5, 9, 12, 14, 18, 21, 24]
OUT = os.environ.get("BASELINE_OUT", os.path.expanduser("~/project/results/manual_baseline.csv"))
_t0, _log = {}, []

def start(qid):
    """Prints the question and starts the stopwatch. Write your SQL, then call check(qid, sql)."""
    print(f"[{qid}] ({G[qid]['tier']}) {G[qid]['question']}")
    _t0[qid] = time.time()

def check(qid, sql):
    """Runs your SQL, compares with the gold result and logs an attempt with the elapsed time."""
    secs = time.time() - _t0[qid]
    df, err = pipeline.run_query(con, sql)
    gold_df, _ = pipeline.run_query(con, G[qid]["sql"])
    ok = evaluate.same_result(df, gold_df)
    _log.append(dict(id=qid, tier=G[qid]["tier"], attempt=sum(r["id"] == qid for r in _log) + 1,
                     secs=round(secs, 1), correct=ok, error=err is not None))
    pd.DataFrame(_log).to_csv(OUT, index=False)
    print(("CORRECT" if ok else "NOT correct yet" + (f" - {err.splitlines()[0]}" if err else "")) + f"  ({secs:.0f}s since start)")

def diagnose(qid, sql):
    """Use when stuck. Prints the database error or the SHAPE of your result vs the expected one (no values, no gold SQL).
    Does not log an attempt and does not stop the clock. Say in the report how often you used it."""
    df, err = pipeline.run_query(con, sql)
    gold_df, gerr = pipeline.run_query(con, G[qid]["sql"])
    if gerr:
        print("The reference query itself failed:", gerr.splitlines()[0]); return
    if err:
        print("Your SQL failed:", " ".join(err.splitlines()[:3])); return
    print(f"Your result: {df.shape[0]} rows x {df.shape[1]} columns {list(df.columns)}")
    print(f"Expected   : {gold_df.shape[0]} rows x {gold_df.shape[1]} columns")
    if df.shape != gold_df.shape:
        print("-> The shape differs: return exactly the columns the question asks for, in that order, and check your filters.")
    else:
        print("-> Same shape, so the values differ: check filters (year, quarter, sector), the aggregate, and the join.")


def summary():
    d = pd.DataFrame(_log)
    rows = []
    for qid, g in d.groupby("id"):
        good = g[g.correct]
        rows.append(dict(id=qid, tier=g.tier.iloc[0], first_try_correct=bool(g.iloc[0].correct),
                         secs_to_correct=good.secs.iloc[0] if len(good) else None, attempts=len(g)))
    s = pd.DataFrame(rows)
    print(s.to_string(index=False)); print("\nmean seconds to a correct query:", round(s.secs_to_correct.mean(), 1))
    return s
