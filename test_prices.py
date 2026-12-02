import duckdb, os
con = duckdb.connect(os.path.expanduser("~/project/finance.duckdb"), read_only=True)

print(con.execute("""
  SELECT year(date) AS yr, count(DISTINCT ticker) AS tickers, count(*) AS rows
  FROM fact_prices GROUP BY yr ORDER BY yr""").df())

print(con.execute("""
  SELECT count(*) AS dup_rows FROM (
    SELECT date, ticker FROM fact_prices GROUP BY date, ticker HAVING count(*) > 1)""").df())

print(con.execute("""
  SELECT min(trading_days), max(trading_days), count(*) FILTER (WHERE trading_days < 50) AS short_quarters
  FROM fact_quarterly""").df())
