SCHEMA_NOTES = """
-- Notes:
-- Use ONLY these tables: dim_company, dim_date, fact_prices, fact_quarterly. Never invent table names.
-- fact_quarterly: one row per ticker per quarter. Columns: ticker, year (INT), quarter (INT 1-4),
--   year_quarter (TEXT label), date, quarter_return, volatility, avg_volume, trading_days.
--   It has NO volume and NO price columns. Filter it with year and quarter. Never join dim_date to it.
-- quarter_return is the percent change in adjusted close over the quarter (0.05 = 5%).
--   volatility is the std dev of daily returns in the quarter. avg_volume is the average daily volume.
-- fact_prices: one row per ticker per day: date, open, high, low, close, adj_close, volume, daily_return.
--   Use it for daily prices and total volume, e.g. SUM(volume) ... WHERE year(date) = 2022.
-- dim_company: ticker, sector, industry, market_cap, ... Sector and industry exist only here; join on ticker.
--   Use the sector column for sector questions. Sectors: Technology, Energy, Utilities, Healthcare,
--   Financial Services, Industrials, Real Estate, Basic Materials, Consumer Cyclical,
--   Consumer Defensive, Communication Services. Industry is a finer-grained label.
-- For multi-step questions use WITH (CTEs) built only from the tables above. For "the top item for each
--   group", use RANK() OVER (PARTITION BY group_col ORDER BY value DESC) and keep rank 1.
-- In a subquery that computes an overall average, use its own table alias; never reuse the outer alias.

-- Example question: Which sector had the lowest average volatility in 2021?
-- SELECT dc.sector, AVG(fq.volatility) AS avg_volatility FROM fact_quarterly fq JOIN dim_company dc ON dc.ticker = fq.ticker WHERE fq.year = 2021 GROUP BY dc.sector ORDER BY avg_volatility ASC LIMIT 1;

-- Example question: Which 3 tickers had the highest return in Q2 2020?
-- SELECT fq.ticker, fq.quarter_return FROM fact_quarterly fq WHERE fq.year = 2020 AND fq.quarter = 2 ORDER BY fq.quarter_return DESC LIMIT 3;

-- Example question: For each quarter of 2021, which ticker had the highest volatility? Show the quarter and ticker.
-- WITH r AS (SELECT quarter, ticker, RANK() OVER (PARTITION BY quarter ORDER BY volatility DESC) AS rk FROM fact_quarterly WHERE year = 2021) SELECT quarter, ticker FROM r WHERE rk = 1;
"""

SCHEMA_NOTES_V1 = """
-- Notes:
-- fact_quarterly has one row per ticker per quarter. Columns: ticker, year (INT), quarter (INT 1-4),
--   year_quarter (TEXT label like '2022-Q3', do not use it for date functions), date (quarter-end DATE).
-- To filter by year use fq.year = 2022. For one quarter use fq.year = 2022 AND fq.quarter = 3.
-- fact_quarterly.quarter_return is the percent change in adjusted close over the quarter (0.05 = 5%).
-- fact_quarterly.volatility is the standard deviation of daily returns in that quarter.
-- fact_prices has one row per ticker per day (date, adj_close, volume, daily_return).
-- Sector and industry are only in dim_company. Join on ticker.

-- Example question: Which sector had the lowest average volatility in 2021?
-- SELECT dc.sector, AVG(fq.volatility) AS avg_volatility FROM fact_quarterly fq JOIN dim_company dc ON dc.ticker = fq.ticker WHERE fq.year = 2021 GROUP BY dc.sector ORDER BY avg_volatility ASC LIMIT 1;

-- Example question: Which 3 tickers had the highest return in Q2 2020?
-- SELECT fq.ticker, fq.quarter_return FROM fact_quarterly fq WHERE fq.year = 2020 AND fq.quarter = 2 ORDER BY fq.quarter_return DESC LIMIT 3;
"""

import os, time
os.environ.setdefault("HF_HOME", "/tmp/hf_cache")
import duckdb
from llama_cpp import Llama

SQL_MODEL  = "/tmp/models/sqlcoder-7b-2.Q4_K_M.gguf"
GEMMA_MODEL = "/tmp/models/gemma-2-9b-it-Q4_K_M.gguf"
DB_PATH = os.path.expanduser("~/project/finance.duckdb")
USE_GPU = False
N_THREADS = 4

def connect(read_only=True):
    return duckdb.connect(DB_PATH, read_only=read_only)

def generate_sql_with_retry(llm, question, schema, con, max_tries=2):
    sql, secs = generate_sql(llm, question, schema)
    df, err = run_query(con, sql)
    tries = 1
    #while err and tries < max_tries:
        #fix_q = (f"{question}\n-- The previous query failed: {sql}\n"
                 #f"-- Error: {err.splitlines()[0]}\n-- Write a corrected query.")
                 #f"-- Error: {" ".join(err.splitlines()[:3])}\n-- Write a corrected query.")
        #sql, s = generate_sql(llm, fix_q, schema)
        #secs += s
        #df, err = run_query(con, sql)
        #tries += 1
    while err and tries < max_tries:
        err_text = " ".join(err.splitlines()[:3])
        fix_q = (f"{question}\n-- The previous query failed: {sql}\n"
                 f"-- Error: {err_text}\n-- Write a corrected query.")
        sql, s = generate_sql(llm, fix_q, schema)
        secs += s
        df, err = run_query(con, sql)
        tries += 1
    return sql, df, err, secs, tries

def get_schema(con):
    rows = con.execute("""SELECT table_name, column_name, data_type
        FROM information_schema.columns WHERE table_schema='main'
        ORDER BY table_name, ordinal_position""").fetchall()
    tables = {}
    for t, c, d in rows:
        tables.setdefault(t, []).append(f"{c} {d}")
    return "\n".join(f"CREATE TABLE {t} ({', '.join(cols)});" for t, cols in tables.items())

def load_model(path, n_ctx=4096):
    return Llama(model_path=path, n_gpu_layers=-1 if USE_GPU else 0,
                 n_threads=N_THREADS, n_ctx=n_ctx, verbose=False)

def unload(llm):
    llm.close()          # frees GPU memory; then run `del llm` in your notebook

def generate_sql(llm, question, schema):
    prompt = f"""### Task
Generate a SQL query to answer [QUESTION]{question}[/QUESTION]

### Instructions
- Use DuckDB SQL syntax.
- If you cannot answer the question with the available database schema, return 'I do not know'

### Database Schema
The query will run on a database with the following schema:
{schema}

### Answer
Given the database schema, here is the SQL query that answers [QUESTION]{question}[/QUESTION]
[SQL]
"""
    t = time.time()
    out = llm(prompt, max_tokens=300, temperature=0, stop=["[/SQL]"])
    sql = out["choices"][0]["text"].split(";")[0].split("```")[0].strip() + ";"
    return sql, time.time() - t

def run_query(con, sql):
    try:
        return con.execute(sql).df(), None
    except Exception as e:
        return None, str(e)

def explain(llm, question, sql, df):
    if df is None or df.empty:
        return "No result to explain.", 0.0
    # Gemma 2 has no system role: everything goes in one user message
    msg = f"""You are a financial analyst. Using ONLY the data below, answer the question in 2-3 sentences.
Do not use any number that is not in the data.

Question: {question}
SQL used: {sql}
Result:
{df.head(20).to_string(index=False)}"""
    t = time.time()
    out = llm.create_chat_completion(messages=[{"role": "user", "content": msg}],
                                     max_tokens=250, temperature=0)
    return out["choices"][0]["message"]["content"].strip(), time.time() - t