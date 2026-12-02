"""Statistical anomaly detection on fact_quarterly (no LLM involved in finding anomalies).

Method: for every ticker, compare each quarter's quarter_return and volatility with that ticker's
OWN history (z-score = (value - ticker mean) / ticker std). Quarters with |z| >= Z are flagged.
Per-ticker history is used because several sectors have only 5-9 priced tickers.
The LLM (Gemma) only EXPLAINS flagged rows afterwards, using only the numbers in each row.

Usage in a notebook (read-only connection, no model needed, safe while an evaluation is running):
    import importlib, anomalies; importlib.reload(anomalies)
    df = anomalies.find_anomalies(z=2.5)      # saves ~/project/results/anomalies.csv
    anomalies.summary(df)
    picks = anomalies.pick_for_explanation(df, k=5)
"""
import os

import numpy as np

import pipeline

RESULTS_DIR = os.path.expanduser("~/project/results")

SQL = """
WITH base AS (
  SELECT fq.ticker, dc.sector, fq.year, fq.quarter, fq.year_quarter,
         fq.quarter_return, fq.volatility
  FROM fact_quarterly fq
  JOIN dim_company dc ON dc.ticker = fq.ticker
  WHERE fq.trading_days >= 50
    AND fq.quarter_return IS NOT NULL
    AND fq.volatility IS NOT NULL
),
stats AS (
  SELECT *,
    AVG(quarter_return)         OVER (PARTITION BY ticker) AS mean_return,
    STDDEV_SAMP(quarter_return) OVER (PARTITION BY ticker) AS std_return,
    AVG(volatility)             OVER (PARTITION BY ticker) AS mean_vol,
    STDDEV_SAMP(volatility)     OVER (PARTITION BY ticker) AS std_vol,
    COUNT(*)                    OVER (PARTITION BY ticker) AS n_quarters,
    AVG(quarter_return)         OVER (PARTITION BY year, quarter) AS market_avg_return,
    COUNT(*)                    OVER (PARTITION BY year, quarter) AS market_n,
    AVG(quarter_return)         OVER (PARTITION BY sector, year, quarter) AS sector_avg_return,
    COUNT(*)                    OVER (PARTITION BY sector, year, quarter) AS sector_n
  FROM base
),
scored AS (
  SELECT *,
    (quarter_return - mean_return) / NULLIF(std_return, 0) AS z_return,
    (volatility - mean_vol)        / NULLIF(std_vol, 0)    AS z_vol
  FROM stats
  WHERE n_quarters >= {min_quarters}
)
SELECT ticker, sector, year_quarter, quarter_return, mean_return, std_return, z_return,
       volatility, mean_vol, z_vol, market_avg_return, market_n, sector_avg_return, sector_n, n_quarters,
       CASE WHEN ABS(z_return) >= {z} AND ABS(z_vol) >= {z} THEN 'return+volatility'
            WHEN ABS(z_return) >= {z} THEN 'return'
            ELSE 'volatility' END AS flag_type
FROM scored
WHERE ABS(z_return) >= {z} OR ABS(z_vol) >= {z}
ORDER BY GREATEST(COALESCE(ABS(z_return), 0), COALESCE(ABS(z_vol), 0)) DESC
"""


def find_anomalies(con=None, z=2.5, min_quarters=20, cluster_share=0.10, save=True):
    """Return a DataFrame of flagged ticker-quarters.

    scope = 'market-wide' when at least `cluster_share` of all priced tickers were flagged in that
    same quarter (e.g. 2020 Q1), otherwise 'idiosyncratic'.
    """
    con = con or pipeline.connect()
    df = con.execute(SQL.format(z=float(z), min_quarters=int(min_quarters))).df()
    if len(df):
        flagged_per_q = df.groupby("year_quarter")["ticker"].transform("count")
        df["quarter_flag_share"] = (flagged_per_q / df["market_n"]).round(3)
        df["scope"] = np.where(df["quarter_flag_share"] >= cluster_share, "market-wide", "idiosyncratic")
    if save:
        os.makedirs(RESULTS_DIR, exist_ok=True)
        df.to_csv(os.path.join(RESULTS_DIR, "anomalies.csv"), index=False)
    return df


def summary(df):
    print(f"{len(df)} flagged ticker-quarters across {df['ticker'].nunique() if len(df) else 0} tickers")
    if not len(df):
        return
    print("\nBy flag type:\n", df.groupby("flag_type").size().to_string())
    print("\nBy scope:\n", df.groupby("scope").size().to_string())
    print("\nQuarters with the most flags (clusters = market-wide events):")
    print(df.groupby("year_quarter").size().sort_values(ascending=False).head(8).to_string())
    cols = ["ticker", "sector", "year_quarter", "quarter_return", "z_return", "z_vol", "scope"]
    print("\nTop 10 by score:\n", df[cols].head(10).round(3).to_string(index=False))


def pick_for_explanation(df, k=5):
    """Mix of rows to explain: the top idiosyncratic ones plus one or two market-wide ones.
    Keeps at most one row per ticker so the examples are varied."""
    if not len(df):
        return df
    idio = df[df["scope"] == "idiosyncratic"].drop_duplicates("ticker").head(max(k - 2, 1))
    wide = df[df["scope"] == "market-wide"].drop_duplicates("ticker").head(2)
    import pandas as pd
    out = pd.concat([idio, wide]).drop_duplicates(["ticker", "year_quarter"]).head(k)
    return out.reset_index(drop=True)
