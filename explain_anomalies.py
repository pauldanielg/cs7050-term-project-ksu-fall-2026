"""Gemma explanations for statistically flagged anomalies (the LLM never finds anomalies, it only explains).

Each prompt contains only the numbers from one flagged row (ticker history, market and sector averages).
Two simple automatic checks help the human review:
  * numbers_not_in_data : decimal/percent numbers in the answer that match no number in the facts
                          (derived figures such as differences also show up here, so check them by hand)
  * outside_knowledge   : words that point to causes not in the data (news, earnings, pandemic, ...)
Neither check catches an unsupported inference, so a human still reads every explanation.

Prompt versions (both kept so results stay reproducible):
  v1 : first version                      -> ~/project/results/anomaly_explanations.csv
  v2 : adds explicit "unusual? YES/NO" lines for return and volatility and a stricter instruction
                                          -> ~/project/results/anomaly_explanations_v2.csv

Usage in a notebook (loads ONE model, Gemma; nothing else should hold a model at the same time):
    import importlib, explain_anomalies; importlib.reload(explain_anomalies)
    res = explain_anomalies.run_explanations(k=5, version="v2")     # about 1-2 min per row on 4 CPU cores
Results are saved after every row and re-running resumes.
"""
import os
import re
import time

import pandas as pd

import anomalies
import pipeline

RESULTS_DIR = os.path.expanduser("~/project/results")
OUT_FILES = {"v1": "anomaly_explanations.csv", "v2": "anomaly_explanations_v2.csv"}

OUTSIDE_WORDS = ["news", "earnings", "announce", "acquisition", "merger", "lawsuit", "guidance", "pandemic",
                 "covid", "coronavirus", "inflation", "oil prices", "interest rate", "recession", "war"]

PROMPTS = {
    "v1": """You are a financial analyst writing for a non-technical reader.
A statistical check flagged the quarter below as unusual. Using ONLY the facts listed, write 2-3 sentences
explaining what was unusual. Say whether the move matched the broader market and sector or stood out from them.
Express returns as percentages. Do NOT mention news, earnings, events or causes that are not in the facts.
If the facts cannot explain why it happened, say that the data shows it was unusual but does not show why.

Facts:
{facts}
""",
    "v2": """You are a financial analyst writing for a non-technical reader.
A statistical check flagged the quarter below. Using ONLY the facts listed, write 2-3 sentences.
Lead with whatever the facts mark as unusual (YES). Never call something unusual if the facts mark it NO.
Then say whether the move matched the broader market and sector, or stood out from them, using the averages given.
Express returns as percentages. Do NOT mention news, earnings, events or causes, and do not guess why it happened;
if useful, say that the data shows it was unusual but does not show why.
When you mention how many stocks were flagged, do not say what they were flagged for.

Facts:
{facts}
""",
}


def _pct(x, d=1):
    return f"{x * 100:.{d}f}%"


def build_facts(r, version="v2", z=2.5):
    lines = [
        f"Ticker: {r['ticker']} (sector: {r['sector']})",
        f"Quarter: {r['year_quarter']}",
    ]
    if version == "v2":
        zr, zv = float(r["z_return"]), float(r["z_vol"])
        lines += [
            f"Is the quarterly return unusual? {'YES' if abs(zr) >= z else 'NO'} "
            f"(z-score {zr:.2f}; unusual means beyond +/-{z})",
            f"Is the daily volatility unusual? {'YES' if abs(zv) >= z else 'NO'} (z-score {zv:.2f})",
        ]
    lines += [
        f"Quarterly return: {_pct(r['quarter_return'])}",
        f"This ticker's usual quarterly return: average {_pct(r['mean_return'])}, typical swing "
        f"(standard deviation) {_pct(r['std_return'])}, based on {int(r['n_quarters'])} quarters",
    ]
    if version == "v1":
        lines.append(f"Z-score of this quarter's return: {r['z_return']:.1f}")
    lines += [
        f"Daily volatility this quarter: {_pct(r['volatility'], 2)} "
        f"(usual average {_pct(r['mean_vol'], 2)}, z-score {r['z_vol']:.1f})",
        f"Average return of all {int(r['market_n'])} priced stocks in the same quarter: {_pct(r['market_avg_return'])}",
        f"Average return of the {int(r['sector_n'])} priced {r['sector']} stocks in the same quarter: "
        f"{_pct(r['sector_avg_return'])}",
        f"Flag type: {r['flag_type']}; scope: {r['scope']} "
        f"({_pct(r['quarter_flag_share'], 0)} of priced stocks were flagged in this quarter)",
    ]
    return "\n".join(lines)


_ANY_NUM = re.compile(r"\d+(?:\.\d+)?")
_CHECK_NUM = re.compile(r"\d+\.\d+|\d+(?=\s*%)")      # numbers with a decimal point or followed by %


def numbers_not_in_data(answer, facts):
    allowed = [float(m) for m in _ANY_NUM.findall(facts)]
    bad = []
    for m in _CHECK_NUM.findall(answer):
        x = float(m)
        if not any(abs(x - a) <= max(0.06, 0.02 * a) for a in allowed):
            bad.append(m)
    return bad


def outside_knowledge(answer):
    return [w for w in OUTSIDE_WORDS if re.search(rf"\b{re.escape(w)}", answer, flags=re.I)]


def explain_row(llm, r, version="v2", z=2.5):
    facts = build_facts(r, version, z)
    t = time.time()
    out = llm.create_chat_completion(
        messages=[{"role": "user", "content": PROMPTS[version].format(facts=facts)}],
        max_tokens=200, temperature=0)
    return out["choices"][0]["message"]["content"].strip(), time.time() - t, facts


def run_explanations(k=5, z=2.5, version="v2"):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_path = os.path.join(RESULTS_DIR, OUT_FILES[version])
    df = anomalies.find_anomalies(z=z, save=False)
    picks = anomalies.pick_for_explanation(df, k=k)
    done = set()
    if os.path.exists(out_path):
        prev = pd.read_csv(out_path)
        done = set(zip(prev["ticker"], prev["year_quarter"]))
    todo = [r for _, r in picks.iterrows() if (r["ticker"], r["year_quarter"]) not in done]
    if not todo:
        print("Nothing left to explain.")
        return pd.read_csv(out_path) if os.path.exists(out_path) else pd.DataFrame()
    llm = pipeline.load_model(pipeline.GEMMA_MODEL, n_ctx=2048)
    try:
        for r in todo:
            text, secs, facts = explain_row(llm, r, version, z)
            rec = dict(prompt_version=version, ticker=r["ticker"], sector=r["sector"], year_quarter=r["year_quarter"],
                       scope=r["scope"], flag_type=r["flag_type"], quarter_return=round(float(r["quarter_return"]), 4),
                       z_return=round(float(r["z_return"]), 2), z_vol=round(float(r["z_vol"]), 2),
                       explanation=text, secs=round(secs, 1),
                       numbers_not_in_data=";".join(numbers_not_in_data(text, facts)),
                       outside_knowledge=";".join(outside_knowledge(text)), facts=facts.replace("\n", " | "))
            pd.DataFrame([rec]).to_csv(out_path, mode="a", header=not os.path.exists(out_path), index=False)
            print(f"--- {rec['ticker']} {rec['year_quarter']} ({rec['scope']}, {rec['secs']}s)")
            print(text)
            if rec["numbers_not_in_data"] or rec["outside_knowledge"]:
                print(f"   CHECK: numbers not in data = [{rec['numbers_not_in_data']}], "
                      f"outside words = [{rec['outside_knowledge']}]")
    finally:
        llm.close()                      # always release the model
    return pd.read_csv(out_path)
