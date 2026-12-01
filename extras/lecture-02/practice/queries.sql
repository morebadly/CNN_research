-- result: sample_prices
SELECT symbol, trade_date, close, volume
FROM prices
WHERE symbol = (SELECT MIN(symbol) FROM prices)
ORDER BY trade_date, symbol
LIMIT 10;

-- result: by_symbol
SELECT symbol, COUNT(*) AS observations, MIN(trade_date) AS first_date,
       MAX(trade_date) AS last_date, AVG(close) AS average_close,
       SUM(amount) AS total_amount
FROM prices
GROUP BY symbol
ORDER BY symbol;

-- result: prices_with_names
SELECT p.symbol, p.trade_date, p.close, s.name
FROM prices AS p
LEFT JOIN securities AS s ON s.symbol = p.symbol
ORDER BY p.symbol, p.trade_date;

-- result: missing_names
SELECT DISTINCT p.symbol
FROM prices AS p
LEFT JOIN securities AS s ON s.symbol = p.symbol
WHERE s.symbol IS NULL
ORDER BY p.symbol;

-- result: join_audit
SELECT (SELECT COUNT(*) FROM prices) AS price_rows,
       COUNT(*) AS joined_rows,
       COUNT(*) - COUNT(s.symbol) AS rows_without_name
FROM prices AS p
LEFT JOIN securities AS s ON s.symbol = p.symbol;

-- result: latest_prices
WITH ranked AS (
    SELECT symbol, trade_date, close,
           ROW_NUMBER() OVER (PARTITION BY symbol ORDER BY trade_date DESC) AS row_number
    FROM prices
)
SELECT symbol, trade_date, close
FROM ranked
WHERE row_number = 1
ORDER BY symbol;

-- result: observed_returns
WITH previous AS (
    SELECT symbol, trade_date, close,
           LAG(close) OVER (PARTITION BY symbol ORDER BY trade_date) AS prev_close
    FROM prices
)
SELECT symbol, trade_date, close, prev_close,
       close / NULLIF(prev_close, 0) - 1.0 AS return_observed
FROM previous
ORDER BY symbol, trade_date;
