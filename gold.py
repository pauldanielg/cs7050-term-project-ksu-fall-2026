"""Gold evaluation set: 25 questions, 4 difficulty tiers, reference SQL for DuckDB.

Questions name the columns to return so that result comparison is fair.
Do NOT copy any of these into SCHEMA_NOTES as few-shot examples.
"""

T1, T2, T3, T4 = "1-simple", "2-aggregation", "3-join", "4-multistep"

GOLD = [
    # ---------------- Tier 1: simple filters / lookups ----------------
    dict(id=1, tier=T1,
         question="How many companies are in the dim_company table?",
         sql="SELECT COUNT(*) FROM dim_company;"),
    dict(id=2, tier=T1,
         question="How many distinct sectors are there?",
         sql="SELECT COUNT(DISTINCT sector) FROM dim_company;"),
    dict(id=3, tier=T1,
         question="What are the 5 largest companies by market cap? Show the ticker and market cap.",
         sql="SELECT ticker, market_cap FROM dim_company WHERE market_cap IS NOT NULL "
             "ORDER BY market_cap DESC LIMIT 5;"),
    dict(id=4, tier=T1,
         question="How many companies are in the Technology sector?",
         sql="SELECT COUNT(*) FROM dim_company WHERE sector = 'Technology';"),
    dict(id=5, tier=T1,
         question="What was the average quarter_return across all stocks in Q4 2022?",
         sql="SELECT AVG(quarter_return) FROM fact_quarterly WHERE year = 2022 AND quarter = 4;"),
    dict(id=6, tier=T1,
         question="What was the closing price of MSFT on 2022-12-30?",
         sql="SELECT close FROM fact_prices WHERE ticker = 'MSFT' AND date = '2022-12-30';"),

    # ---------------- Tier 2: aggregation / group by on one table ----------------
    dict(id=7, tier=T2,
         question="How many companies are in each sector? Show the sector and the company count.",
         sql="SELECT sector, COUNT(*) AS company_count FROM dim_company GROUP BY sector;"),
    dict(id=8, tier=T2,
         question="What was the total trading volume of MSFT in 2021?",
         sql="SELECT SUM(volume) FROM fact_prices WHERE ticker = 'MSFT' AND year(date) = 2021;"),
    dict(id=9, tier=T2,
         question="What was the highest daily closing price of MSFT in 2023?",
         sql="SELECT MAX(close) FROM fact_prices WHERE ticker = 'MSFT' AND year(date) = 2023;"),
    dict(id=10, tier=T2,
         question="How many tickers had a positive quarter_return in Q1 2021?",
         sql="SELECT COUNT(*) FROM fact_quarterly WHERE year = 2021 AND quarter = 1 AND quarter_return > 0;"),
    dict(id=11, tier=T2,
         question="What was the average quarterly volatility across all stocks in each year from 2019 to 2022? Show the year and the average volatility.",
         sql="SELECT year, AVG(volatility) AS avg_volatility FROM fact_quarterly "
             "WHERE year BETWEEN 2019 AND 2022 GROUP BY year;"),
    dict(id=12, tier=T2,
         question="Which ticker had the highest average daily trading volume in 2022? Show the ticker and the average volume.",
         sql="SELECT ticker, AVG(volume) AS avg_volume FROM fact_prices WHERE year(date) = 2022 "
             "GROUP BY ticker ORDER BY avg_volume DESC LIMIT 1;"),

    # ---------------- Tier 3: joins with dim_company ----------------
    dict(id=13, tier=T3,
         question="Which sector had the lowest average quarter_return in 2020? Show the sector and the average return.",
         sql="SELECT dc.sector, AVG(fq.quarter_return) AS avg_return FROM fact_quarterly fq "
             "JOIN dim_company dc ON dc.ticker = fq.ticker WHERE fq.year = 2020 "
             "GROUP BY dc.sector ORDER BY avg_return ASC LIMIT 1;"),
    dict(id=14, tier=T3,
         question="What was the average volatility of each sector in 2022? Show the sector and the average volatility.",
         sql="SELECT dc.sector, AVG(fq.volatility) AS avg_volatility FROM fact_quarterly fq "
             "JOIN dim_company dc ON dc.ticker = fq.ticker WHERE fq.year = 2022 GROUP BY dc.sector;"),
    dict(id=15, tier=T3,
         question="How many Energy sector companies had a positive quarter_return in Q3 2021?",
         sql="SELECT COUNT(*) FROM fact_quarterly fq JOIN dim_company dc ON dc.ticker = fq.ticker "
             "WHERE dc.sector = 'Energy' AND fq.year = 2021 AND fq.quarter = 3 AND fq.quarter_return > 0;"),
    dict(id=16, tier=T3,
         question="List the 3 Healthcare tickers with the highest quarter_return in Q1 2023. Show the ticker and quarter_return.",
         sql="SELECT fq.ticker, fq.quarter_return FROM fact_quarterly fq "
             "JOIN dim_company dc ON dc.ticker = fq.ticker "
             "WHERE dc.sector = 'Healthcare' AND fq.year = 2023 AND fq.quarter = 1 "
             "ORDER BY fq.quarter_return DESC LIMIT 3;"),
    dict(id=17, tier=T3,
         question="What was the total trading volume of the Technology sector in 2022?",
         sql="SELECT SUM(fp.volume) FROM fact_prices fp JOIN dim_company dc ON dc.ticker = fp.ticker "
             "WHERE dc.sector = 'Technology' AND year(fp.date) = 2022;"),
    dict(id=18, tier=T3,
         question="Which sector had the highest average daily trading volume in 2021? Show the sector and the average volume.",
         sql="SELECT dc.sector, AVG(fp.volume) AS avg_volume FROM fact_prices fp "
             "JOIN dim_company dc ON dc.ticker = fp.ticker WHERE year(fp.date) = 2021 "
             "GROUP BY dc.sector ORDER BY avg_volume DESC LIMIT 1;"),
    dict(id=19, tier=T3,
         question="What was the average closing price of Financial Services stocks on 2022-06-30?",
         sql="SELECT AVG(fp.close) FROM fact_prices fp JOIN dim_company dc ON dc.ticker = fp.ticker "
             "WHERE dc.sector = 'Financial Services' AND fp.date = '2022-06-30';"),

    # ---------------- Tier 4: multi-step (CTE / subquery / window / conditional agg) ----------------
    dict(id=20, tier=T4,
         question="How many companies had a Q2 2022 quarter_return above the average Q2 2022 quarter_return of their own sector?",
         sql="WITH s AS (SELECT dc.sector, AVG(fq.quarter_return) AS sector_avg FROM fact_quarterly fq "
             "JOIN dim_company dc ON dc.ticker = fq.ticker WHERE fq.year = 2022 AND fq.quarter = 2 "
             "GROUP BY dc.sector) "
             "SELECT COUNT(*) FROM fact_quarterly fq JOIN dim_company dc ON dc.ticker = fq.ticker "
             "JOIN s ON s.sector = dc.sector "
             "WHERE fq.year = 2022 AND fq.quarter = 2 AND fq.quarter_return > s.sector_avg;"),
    dict(id=21, tier=T4,
         question="For each year from 2019 to 2022, which sector had the highest average quarter_return? Show the year and the sector.",
         sql="WITH t AS (SELECT fq.year, dc.sector, AVG(fq.quarter_return) AS avg_return "
             "FROM fact_quarterly fq JOIN dim_company dc ON dc.ticker = fq.ticker "
             "WHERE fq.year BETWEEN 2019 AND 2022 GROUP BY fq.year, dc.sector), "
             "r AS (SELECT year, sector, RANK() OVER (PARTITION BY year ORDER BY avg_return DESC) AS rk FROM t) "
             "SELECT year, sector FROM r WHERE rk = 1;"),
    dict(id=22, tier=T4,
         question="How many tickers had a positive quarter_return in every quarter of 2021?",
         sql="SELECT COUNT(*) FROM (SELECT ticker FROM fact_quarterly WHERE year = 2021 "
             "GROUP BY ticker HAVING COUNT(*) = 4 AND MIN(quarter_return) > 0);"),
    dict(id=23, tier=T4,
         question="What was the difference between the average quarter_return of the Energy sector and the Utilities sector in 2022 (Energy minus Utilities)?",
         sql="SELECT AVG(CASE WHEN dc.sector = 'Energy' THEN fq.quarter_return END) - "
             "AVG(CASE WHEN dc.sector = 'Utilities' THEN fq.quarter_return END) AS diff "
             "FROM fact_quarterly fq JOIN dim_company dc ON dc.ticker = fq.ticker "
             "WHERE fq.year = 2022 AND dc.sector IN ('Energy', 'Utilities');"),
    dict(id=24, tier=T4,
         question="How many tickers had a Q4 2022 volatility above the average Q4 2022 volatility of all tickers?",
         sql="SELECT COUNT(*) FROM fact_quarterly WHERE year = 2022 AND quarter = 4 "
             "AND volatility > (SELECT AVG(volatility) FROM fact_quarterly WHERE year = 2022 AND quarter = 4);"),
    dict(id=25, tier=T4,
         question="Which sector had the biggest increase in average quarter_return from Q1 2020 to Q2 2020? Show the sector and the increase.",
         sql="SELECT dc.sector, "
             "AVG(CASE WHEN fq.quarter = 2 THEN fq.quarter_return END) - "
             "AVG(CASE WHEN fq.quarter = 1 THEN fq.quarter_return END) AS increase "
             "FROM fact_quarterly fq JOIN dim_company dc ON dc.ticker = fq.ticker "
             "WHERE fq.year = 2020 AND fq.quarter IN (1, 2) "
             "GROUP BY dc.sector ORDER BY increase DESC LIMIT 1;"),
]
