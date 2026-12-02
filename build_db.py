import os, duckdb
data = os.path.expanduser("~/project/data")
con = duckdb.connect(os.path.expanduser("~/project/finance.duckdb"))

con.execute(f"""
CREATE OR REPLACE TABLE dim_company AS
SELECT Symbol AS ticker, Shortname AS short_name, Longname AS company_name,
       Sector AS sector, Industry AS industry, Exchange AS exchange,
       Marketcap AS market_cap, Ebitda AS ebitda,
       Revenuegrowth AS revenue_growth, Weight AS index_weight
FROM read_csv_auto('{data}/sp500_companies.csv')
""")

con.execute(f"""
CREATE OR REPLACE TABLE fact_prices AS
SELECT *, adj_close / LAG(adj_close) OVER (PARTITION BY ticker ORDER BY date) - 1 AS daily_return
FROM (
  SELECT CAST("Date" AS DATE) AS date, Symbol AS ticker,
         Open AS open, High AS high, Low AS low, Close AS close,
         "Adj Close" AS adj_close, Volume AS volume
  FROM read_csv_auto('{data}/sp500_stocks.csv')
  WHERE "Adj Close" IS NOT NULL
)
""")

con.execute("""
CREATE OR REPLACE TABLE dim_date AS
SELECT DISTINCT date, year(date) AS year, quarter(date) AS quarter, month(date) AS month,
       year(date) || '-Q' || quarter(date) AS year_quarter
FROM fact_prices
""")

con.execute("""
CREATE OR REPLACE TABLE fact_quarterly AS
SELECT f.ticker, d.year, d.quarter, d.year_quarter,
       max(f.date) AS date,
       arg_max(f.adj_close, f.date) / arg_min(f.adj_close, f.date) - 1 AS quarter_return,
       stddev(f.daily_return) AS volatility,
       avg(f.volume) AS avg_volume,
       count(*) AS trading_days
FROM fact_prices f JOIN dim_date d USING (date)
GROUP BY f.ticker, d.year, d.quarter, d.year_quarter
""")

for t in ["dim_company", "dim_date", "fact_prices", "fact_quarterly"]:
    print(t, con.execute(f"SELECT count(*) FROM {t}").fetchone()[0], "rows")
print(con.execute("""SELECT c.sector, round(avg(q.quarter_return),4) AS avg_return
    FROM fact_quarterly q JOIN dim_company c USING (ticker)
    WHERE q.year = 2022 GROUP BY c.sector ORDER BY avg_return DESC""").df())

con.close()