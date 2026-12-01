-- 证券说明可以不齐全。由查询核对缺失名称，原始行情仍可入库。
CREATE TABLE securities (
    symbol TEXT NOT NULL PRIMARY KEY,
    name TEXT NOT NULL CHECK (length(name) > 0)
);

CREATE TABLE prices (
    symbol TEXT NOT NULL CHECK (length(symbol) > 0),
    trade_date TEXT NOT NULL CHECK (length(trade_date) = 10),
    open REAL NOT NULL CHECK (open > 0),
    high REAL NOT NULL CHECK (high >= open AND high >= close AND high >= low),
    low REAL NOT NULL CHECK (low > 0 AND low <= open AND low <= close),
    close REAL NOT NULL CHECK (close > 0),
    volume INTEGER NOT NULL CHECK (typeof(volume) = 'integer' AND volume >= 0),
    amount REAL NOT NULL CHECK (amount >= 0),
    PRIMARY KEY (symbol, trade_date)
);

CREATE INDEX prices_by_date ON prices (trade_date);
