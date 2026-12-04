"""Charts for the report. Reads ~/project/results, writes PNGs to ~/project/figures. No model needed.

Usage in a notebook (or: python make_charts.py):
    import importlib, make_charts; importlib.reload(make_charts)
    make_charts.make_all()
If matplotlib is missing:  pip install --user matplotlib "numpy<2"
"""
import json
import os

import matplotlib

matplotlib.use("Agg")                    # draw to files, works on a server without a display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RES = os.path.expanduser("~/project/results")
FIG = os.path.expanduser("~/project/figures")
TIERS = ["1-simple", "2-aggregation", "3-join", "4-multistep"]
RUNS = {"v1 dev (GPU)": "v1gpu", "v2 dev (CPU)": "v2cpu",
        "v1 held-out (CPU)": "v1h_cpu", "v2 held-out (CPU)": "v2h_cpu"}


def _load(tag):
    with open(os.path.join(RES, f"eval_{tag}.jsonl")) as f:
        return pd.DataFrame([json.loads(line) for line in f if line.strip()])


def _save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    path = os.path.join(FIG, name)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved", path)


def accuracy_by_tier():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    panels = [("25-question dev set (prompt tuned on it)", ("v1gpu", "v2cpu")),
              ("10-question held-out set", ("v1h_cpu", "v2h_cpu"))]
    for ax, (title, (t1, t2)) in zip(axes, panels):
        d1, d2 = _load(t1), _load(t2)
        a1 = d1.groupby("tier").correct_final.mean().reindex(TIERS).fillna(0)
        a2 = d2.groupby("tier").correct_final.mean().reindex(TIERS).fillna(0)
        n = d2.groupby("tier").size().reindex(TIERS).fillna(0).astype(int)
        x, w = np.arange(len(TIERS)), 0.38
        b1 = ax.bar(x - w / 2, a1.values, w, label=f"v1 prompt (overall {d1.correct_final.mean():.0%})")
        b2 = ax.bar(x + w / 2, a2.values, w, label=f"v2 prompt (overall {d2.correct_final.mean():.0%})")
        ax.bar_label(b1, labels=[f"{v:.0%}" for v in a1.values], fontsize=8)
        ax.bar_label(b2, labels=[f"{v:.0%}" for v in a2.values], fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{t}\n(n={n[t]})" for t in TIERS], fontsize=8)
        ax.set_ylim(0, 1.15)
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=8, loc="upper right")
    axes[0].set_ylabel("execution accuracy (after retry)")
    fig.suptitle("Text-to-SQL accuracy by question difficulty", fontsize=12)
    _save(fig, "accuracy_by_tier.png")


def latency_by_tier():
    fig, ax = plt.subplots(figsize=(9, 4.6))
    x, w = np.arange(len(TIERS)), 0.2
    for i, (name, tag) in enumerate(RUNS.items()):
        d = _load(tag)
        s = d.groupby("tier").secs_total.mean().reindex(TIERS)
        ax.bar(x + (i - 1.5) * w, s.values, w, label=f"{name}: {d.secs_total.mean():.1f} s average")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(TIERS, fontsize=9)
    ax.set_ylabel("seconds per question (log scale)")
    ax.set_title("Latency by difficulty and hardware (GPU = GTX 1080 Ti, CPU = 4 cores)", fontsize=10)
    ax.legend(fontsize=8)
    _save(fig, "latency_by_tier.png")


def anomaly_flags():
    a = pd.read_csv(os.path.join(RES, "anomalies.csv"))
    years = a["year_quarter"].str[:4].astype(int)
    allq = [f"{y}-Q{q}" for y in range(years.min(), years.max() + 1) for q in range(1, 5)]
    counts = a.groupby(["year_quarter", "scope"]).size().unstack(fill_value=0).reindex(allq, fill_value=0)
    for c in ("market-wide", "idiosyncratic"):
        if c not in counts:
            counts[c] = 0
    fig, ax = plt.subplots(figsize=(11, 4.2))
    x = np.arange(len(allq))
    ax.bar(x, counts["market-wide"], label="market-wide (>=10% of stocks flagged)")
    ax.bar(x, counts["idiosyncratic"], bottom=counts["market-wide"], label="idiosyncratic")
    totals = counts.sum(axis=1)
    for q in totals.nlargest(2).index:
        i = allq.index(q)
        ax.annotate(f"{q}: {int(totals[q])}", (i, totals[q]), ha="center", va="bottom", fontsize=8)
    ticks = [i for i, q in enumerate(allq) if q.endswith("Q1")]
    ax.set_xticks(ticks)
    ax.set_xticklabels([allq[i][:4] for i in ticks], rotation=45, fontsize=8)
    ax.set_ylabel("flagged ticker-quarters")
    ax.set_title(f"Statistical anomalies per quarter (|z| >= 2.5), {len(a)} flags in total", fontsize=10)
    ax.legend(fontsize=8)
    _save(fig, "anomaly_flags_by_quarter.png")


def make_all():
    accuracy_by_tier()
    latency_by_tier()
    anomaly_flags()


if __name__ == "__main__":
    make_all()
