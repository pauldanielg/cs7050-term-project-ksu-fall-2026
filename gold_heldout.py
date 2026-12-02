"""Held-out set: 10 questions NOT used to design the v2 prompt.

RULES (important for an honest result):
  * Run each prompt version on this set once. Do NOT edit the prompt after reading these failures.
    If you do, this set is no longer held out; say so in the report.
  * Do not copy any of these questions into SCHEMA_NOTES as examples.
IDs start at 101 so they never clash with gold.py.
"""

T1, T2, T3, T4 = "1-simple", "2-aggregation", "3-join", "4-multistep"

HELDOUT = [
    # ---------------- Tier 1: simple ----------------
    dict(id=101, tier=T1,
         question="Which company has the highest ebitda? Show the ticker and ebitda.",
         sql="SELECT ticker, ebitda FROM dim_company WHERE ebitda IS NOT NULL "
             "ORDER BY ebitda DESC LIMIT 1;"),
    dict(id=102, tier=T1,
         question="What was the lowest closing price of NVDA in 2015?",
         sql="SELECT MIN(close) FROM fact_prices WHERE ticker = 'NVDA' AND year(date) = 2015;"),

    # ---------------- Tier 2: aggregation on one table ----------------
    dict(id=103, tier=T2,
         question="On how many trading days in 2019 did MSFT close higher than it opened?",
         sql="SELECT COUNT(*) FROM fact_prices WHERE ticker = 'MSFT' AND year(date) = 2019 AND close > open;"),
    dict(id=104, tier=T2,
         question="What was the average daily trading volume of NVDA in each year from 2018 to 2020? Show the year and the average volume.",
         sql="SELECT year(date) AS yr, AVG(volume) AS avg_volume FROM fact_prices "
             "WHERE ticker = 'NVDA' AND year(date) BETWEEN 2018 AND 2020 GROUP BY year(date);"),

    # ---------------- Tier 3: joins with dim_company ----------------
    dict(id=105, tier=T3,
         question="How many Real Estate companies had a negative quarter_return in Q1 2020?",
         sql="SELECT COUNT(*) FROM fact_quarterly fq JOIN dim_company dc ON dc.ticker = fq.ticker "
             "WHERE dc.sector = 'Real Estate' AND fq.year = 2020 AND fq.quarter = 1 AND fq.quarter_return < 0;"),
    dict(id=106, tier=T3,
         question="What was the total trading volume of the Healthcare sector in 2018?",
         sql="SELECT SUM(fp.volume) FROM fact_prices fp JOIN dim_company dc ON dc.ticker = fp.ticker "
             "WHERE dc.sector = 'Healthcare' AND year(fp.date) = 2018;"),
    dict(id=107, tier=T3,
         question="Which 3 sectors had the highest average volatility in 2023? Show the sector and the average volatility.",
         sql="SELECT dc.sector, AVG(fq.volatility) AS avg_volatility FROM fact_quarterly fq "
             "JOIN dim_company dc ON dc.ticker = fq.ticker WHERE fq.year = 2023 "
             "GROUP BY dc.sector ORDER BY avg_volatility DESC LIMIT 3;"),

    # ---------------- Tier 4: multi-step ----------------
    dict(id=108, tier=T4,
         question="For each year from 2020 to 2023, which sector had the lowest average quarter_return? Show the year and the sector.",
         sql="WITH t AS (SELECT fq.year, dc.sector, AVG(fq.quarter_return) AS avg_return "
             "FROM fact_quarterly fq JOIN dim_company dc ON dc.ticker = fq.ticker "
             "WHERE fq.year BETWEEN 2020 AND 2023 GROUP BY fq.year, dc.sector), "
             "r AS (SELECT year, sector, RANK() OVER (PARTITION BY year ORDER BY avg_return ASC) AS rk FROM t) "
             "SELECT year, sector FROM r WHERE rk = 1;"),
    dict(id=109, tier=T4,
         question="How many tickers had a quarter_return below -10% in at least two quarters of 2022?",
         sql="SELECT COUNT(*) FROM (SELECT ticker FROM fact_quarterly "
             "WHERE year = 2022 AND quarter_return < -0.10 GROUP BY ticker HAVING COUNT(*) >= 2);"),
    dict(id=110, tier=T4,
         question="How many tickers had a Q3 2021 avg_volume above the average Q3 2021 avg_volume of all tickers?",
         sql="SELECT COUNT(*) FROM fact_quarterly WHERE year = 2021 AND quarter = 3 "
             "AND avg_volume > (SELECT AVG(avg_volume) FROM fact_quarterly WHERE year = 2021 AND quarter = 3);"),
]
