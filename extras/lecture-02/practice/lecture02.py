"""Reproduce the lecture 02 practice using simulated or locally supplied quotes."""

from __future__ import annotations

import argparse
from contextlib import closing
import csv
from decimal import Decimal, InvalidOperation
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import platform
import re
import sqlite3
import sys
from tempfile import TemporaryDirectory
from uuid import uuid4

import pandas as pd


HERE = Path(__file__).resolve().parent
KEY = ["symbol", "trade_date"]
OHLC = ["open", "high", "low", "close"]
NUMERIC = OHLC + ["volume", "amount"]
COLUMNS = KEY + NUMERIC
AKSHARE_COLUMNS = dict(zip(
    ["股票代码", "日期", "开盘", "最高", "最低", "收盘", "成交量", "成交额"],
    COLUMNS,
))


def demo_inputs() -> tuple[bytes, bytes]:
    rows = []
    for symbol, base in (("DEMO01", 10), ("DEMO02", 20)):
        for index, date in enumerate(pd.bdate_range("2024-01-02", periods=24)):
            close = round(base + index * 0.1 - (1 if index == 21 else 0), 2)
            rows.append((symbol, date.strftime("%Y-%m-%d"), close, close + 0.2,
                         close - 0.2, close, 1000, close * 1000))
    frame = pd.DataFrame(rows, columns=COLUMNS)
    frame.loc[1, "volume"] = -100
    frame.loc[2, "high"] = 1
    frame.loc[3, "trade_date"] = "bad-date"
    frame.loc[4, "amount"] = float("nan")
    conflict = frame.iloc[[5]].assign(volume=1200)
    frame = pd.concat([frame.iloc[::-1], frame.iloc[[0]], conflict], ignore_index=True)
    names = "symbol,name\nDEMO01,虚构甲\nDEMO03,只有说明无行情\n"
    return frame.to_csv(index=False).encode(), names.encode()


def read_inputs(args: argparse.Namespace) -> tuple[bytes, bytes | None, dict, str | None]:
    names = args.securities.read_bytes() if args.securities else None
    if args.demo:
        raw, demo_names = demo_inputs()
        metadata = {
            "data_kind": "simulated", "source": "deterministic teaching data",
            "price_basis": "raw", "volume_unit": "share", "amount_unit": "CNY",
        }
        return raw, demo_names if names is None else names, metadata, None

    if args.akshare:
        manifest = json.loads((args.akshare / "manifest.json").read_text(encoding="utf-8-sig"))
        symbol = manifest["symbol"]
        if not isinstance(symbol, str) or not re.fullmatch(r"[0-9]{6}", symbol):
            raise ValueError("AkShare 清单的 symbol 必须是六位股票代码")
        filename = f"{symbol}_raw.csv"
        raw = (args.akshare / filename).read_bytes()
        entry = manifest["files"][filename]
        if entry["adjust"] != "" or entry["sha256"].lower() != sha256(raw).hexdigest():
            raise ValueError("AkShare 原始价 CSV 的复权标记或 SHA-256 与清单不符")
        if manifest["volume_unit"] != "lot (手)" or manifest["amount_unit"] != "CNY":
            raise ValueError("AkShare 清单的成交量或成交额单位与课堂采集脚本不符")
        metadata = {
            "data_kind": "market", "source": manifest["source"], "price_basis": "raw",
            "volume_unit": "lot", "amount_unit": "CNY", "symbol": symbol,
            "collected_at": manifest["fetched_at_utc"], "source_version": manifest["akshare"],
            "requested_start": manifest["start"], "requested_end": manifest["end"],
        }
        return raw, names, metadata, symbol

    metadata = json.loads(args.metadata.read_text(encoding="utf-8-sig"))
    if not isinstance(metadata, dict):
        raise ValueError("--metadata 必须是 JSON 对象")
    required = ["data_kind", "source", "price_basis", "volume_unit", "amount_unit"]
    if metadata.get("data_kind") == "market":
        required += ["collected_at", "source_version"]
    if any(not isinstance(metadata.get(key), str) or not metadata[key].strip() for key in required):
        raise ValueError(f"--metadata 必须填写以下文本字段：{', '.join(required)}")
    return args.csv.read_bytes(), names, {key: metadata[key] for key in required}, None


def read_csv_table(raw: bytes) -> pd.DataFrame:
    reader = csv.reader(StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
    headers = next(reader, [])
    if not headers or len(set(headers)) != len(headers):
        raise ValueError("CSV 缺少表头或表头有重复列名")
    rows = []
    for row in reader:
        if not row:
            continue
        if len(row) != len(headers):
            raise ValueError(f"CSV 第 {reader.line_num} 行的字段数与表头不一致")
        rows.append(row)
    return pd.DataFrame(rows, columns=headers, dtype="string")


def read_quotes(raw: bytes, symbol: str | None) -> pd.DataFrame:
    frame = read_csv_table(raw)
    frame = frame.rename(columns=AKSHARE_COLUMNS)
    if not frame.columns.is_unique:
        raise ValueError("同一个行情字段出现了两次，请核对列名")
    if symbol is not None:
        if "symbol" not in frame:
            frame["symbol"] = symbol
        elif not frame["symbol"].str.strip().eq(symbol).all():
            raise ValueError("AkShare CSV 内的代码与清单不符")
    missing = sorted(set(COLUMNS) - set(frame.columns))
    if missing:
        raise ValueError(f"行情缺少必要字段：{', '.join(missing)}")
    frame = frame[COLUMNS].copy()
    frame.insert(0, "raw_row_id", range(1, len(frame) + 1))
    return frame


def volume_in_shares(value: str, volume_unit: str) -> int | None:
    try:
        volume = Decimal(value)
    except InvalidOperation:
        return None
    if not volume.is_finite() or volume < 0:
        return None
    if volume.is_zero():
        return 0
    exponent_shift = 2 if volume_unit == "lot" else 0
    if not 0 <= volume.adjusted() + exponent_shift <= 18:
        return None
    sign, digits, exponent = volume.as_tuple()
    shares = Decimal((sign, digits, exponent + exponent_shift))
    if shares > 2**63 - 1 or shares != shares.to_integral_value():
        return None
    return int(shares)


def clean_quotes(raw: pd.DataFrame, volume_unit: str) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    work = raw[COLUMNS].apply(lambda column: column.str.strip())
    exact = work.duplicated(keep="first")
    valid_dates = pd.to_datetime(work["trade_date"], format="%Y-%m-%d", errors="coerce")
    valid_dates = valid_dates.notna() & work["trade_date"].str.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
    valid_keys = ~exact & work["symbol"].ne("") & valid_dates
    conflict_rows = work.loc[valid_keys, KEY].duplicated(keep=False)
    conflicting = conflict_rows.reindex(work.index, fill_value=False)
    num = work[NUMERIC].apply(pd.to_numeric, errors="coerce")

    # 成交量逐行用 Decimal 转换，避免 float 舍入把大整数错当成可入库的值。
    volume_shares = pd.Series(
        [volume_in_shares(value, volume_unit) for value in work["volume"]],
        index=work.index, dtype=object,
    )
    reasons = pd.DataFrame({
        "exact_duplicate": exact,
        "conflicting_duplicate_key": conflicting,
        "missing_symbol": work["symbol"].eq(""),
        "invalid_date": ~valid_dates,
        "missing_or_non_numeric": num.isna().any(axis=1),
        "non_finite_numeric": num.isin([float("inf"), -float("inf")]).any(axis=1),
        "nonpositive_price": num[OHLC].le(0).any(axis=1),
        "invalid_ohlc": (num["high"] < num[["open", "close", "low"]].max(axis=1))
        | (num["low"] > num[["open", "close"]].min(axis=1)),
        "negative_activity": num[["volume", "amount"]].lt(0).any(axis=1),
        "invalid_volume_shares": volume_shares.isna() & ~num["volume"].lt(0),
    })
    reasons.loc[exact, reasons.columns[2:]] = False
    rejected = reasons.any(axis=1)
    quarantine = raw.loc[rejected].copy()
    quarantine["reason"] = ["|".join(reasons.columns[row]) for row in reasons.loc[rejected].to_numpy()]
    clean = work.loc[~rejected, KEY].join(num.loc[~rejected, NUMERIC].astype(float))
    clean["volume"] = volume_shares.loc[~rejected].astype("int64")
    clean = clean.sort_values(KEY).reset_index(drop=True)
    if len(raw) != len(clean) + len(quarantine) or clean.duplicated(KEY).any():
        raise RuntimeError("行情对账或主键检查失败")
    return clean, quarantine, {name: int(count) for name, count in reasons.sum().items()}


def calculate_features(clean: pd.DataFrame) -> pd.DataFrame:
    features = clean.sort_values(KEY).copy()
    close_by_symbol = features.groupby("symbol", sort=False)["close"]
    features["prev_date"] = features.groupby("symbol", sort=False)["trade_date"].shift(1)
    features["prev_close"] = close_by_symbol.shift(1)
    features["return_observed"] = features["close"].div(features["prev_close"]).sub(1)
    for window in (5, 20):
        features[f"ma{window}"] = close_by_symbol.transform(
            lambda prices: prices.rolling(window, min_periods=window).mean()
        )
    return features


def query_database(path: Path, clean: pd.DataFrame, names: bytes | None) -> dict[str, pd.DataFrame]:
    securities = []
    if names is not None:
        frame = read_csv_table(names)
        if not {"symbol", "name"}.issubset(frame.columns):
            raise ValueError("证券说明 CSV 必须包含 symbol,name 两列")
        frame = frame[["symbol", "name"]].apply(lambda column: column.str.strip())
        if frame.eq("").any().any() or frame["symbol"].duplicated().any():
            raise ValueError("证券说明的代码必须唯一，代码和名称均不能为空")
        securities = list(frame.itertuples(index=False, name=None))

    sql = (HERE / "queries.sql").read_text(encoding="utf-8")
    sections = re.split(r"^-- result: ([a-z_]+)\s*$", sql, flags=re.MULTILINE)
    with closing(sqlite3.connect(path)) as database, database:
        database.executescript((HERE / "schema.sql").read_text(encoding="utf-8"))
        database.executemany("INSERT INTO securities (symbol, name) VALUES (?, ?)", securities)
        database.executemany(
            """INSERT INTO prices (symbol, trade_date, open, high, low, close, volume, amount)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            clean[COLUMNS].itertuples(index=False, name=None),
        )
        if database.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise RuntimeError("SQLite 完整性检查失败")
        return {name: pd.read_sql_query(query, database)
                for name, query in zip(sections[1::2], sections[2::2])}


def verify_queries(features: pd.DataFrame, results: dict[str, pd.DataFrame]) -> dict:
    columns = ["close", "prev_close", "return_observed"]
    pandas_values = features[KEY + columns]
    sql_values = results["observed_returns"][KEY + columns]
    joined = pandas_values.merge(sql_values, on=KEY, how="outer", validate="one_to_one",
                                 suffixes=("_pd", "_sql"), indicator=True)
    if not joined["_merge"].eq("both").all():
        raise RuntimeError("Python 与 SQL 的行情键集合不一致")
    for column in columns:
        left, right = joined[f"{column}_pd"], joined[f"{column}_sql"]
        pd.testing.assert_series_equal(left.astype(float), right.astype(float), check_names=False,
                                       check_exact=False, rtol=1e-12, atol=1e-12)
    audit = results["join_audit"].iloc[0]
    if not audit["price_rows"] == audit["joined_rows"] == len(features):
        raise RuntimeError("证券说明连接改变了行情行数")
    return {"same_keys_nulls_and_values": True, "left_join_preserves_rows": True}


def run(args: argparse.Namespace) -> dict:
    raw, names, metadata, symbol = read_inputs(args)
    if metadata["data_kind"] not in {"market", "simulated"} or metadata["price_basis"] != "raw":
        raise ValueError("数据类型须为 market 或 simulated，价格口径须为 raw")
    if metadata["volume_unit"] not in {"share", "lot"} or metadata["amount_unit"] != "CNY":
        raise ValueError("成交量单位须为 share 或 lot，成交额单位须为 CNY")
    if sqlite3.sqlite_version_info < (3, 25):
        raise RuntimeError("SQLite 3.25 或更新版本才支持窗口函数")

    output = args.output.absolute()
    if output.exists():
        raise FileExistsError(f"请选择新的输出目录：{output}")
    quotes = read_quotes(raw, symbol)
    clean, quarantine, counts = clean_quotes(quotes, metadata["volume_unit"])
    features = calculate_features(clean)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="lecture02-", dir=output.parent) as staging:
        package = Path(staging) / "package"
        package.mkdir()
        results = query_database(package / "research.sqlite", clean, names)
        checks = verify_queries(features, results)
        report = {
            "input": metadata, "raw_sha256": sha256(raw).hexdigest(),
            "raw_securities_sha256": sha256(names).hexdigest() if names is not None else None,
            "raw_rows": len(quotes), "clean_rows": len(clean), "quarantine_rows": len(quarantine),
            "reason_counts": counts, "clean_symbols": sorted(clean["symbol"].unique().tolist()),
            "clean_start": None if clean.empty else clean["trade_date"].min(),
            "clean_end": None if clean.empty else clean["trade_date"].max(),
            "clean_volume_unit": "share", "checks": checks,
            "versions": {"python": platform.python_version(), "pandas": pd.__version__,
                         "sqlite": sqlite3.sqlite_version},
        }
        (package / "raw_prices.csv").write_bytes(raw)
        if names is not None:
            (package / "raw_securities.csv").write_bytes(names)
        clean.to_csv(package / "clean_prices.csv", index=False)
        quarantine.to_csv(package / "quarantine.csv", index=False)
        features.to_csv(package / "features.csv", index=False)
        (package / "quality_report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        query_dir = package / "query_results"
        query_dir.mkdir()
        for name, result in results.items():
            result.to_csv(query_dir / f"{name}.csv", index=False)
        if output.exists():
            raise FileExistsError(f"请选择新的输出目录：{output}")
        package.rename(output)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--demo", action="store_true", help="使用内置模拟行情")
    inputs.add_argument("--csv", type=Path, help="UTF-8 原始价 CSV")
    inputs.add_argument("--akshare", type=Path, help="上游采集脚本生成的快照目录")
    parser.add_argument("--metadata", type=Path, help="--csv 输入的出处和口径 JSON")
    parser.add_argument("--securities", type=Path, help="可选的证券代码和名称 CSV")
    parser.add_argument("--output", type=Path, required=True, help="尚未创建的输出目录")
    default_output = HERE / "work" / f"demo-{uuid4().hex[:8]}"
    args = parser.parse_args(sys.argv[1:] or ["--demo", "--output", str(default_output)])
    if (args.csv is None) != (args.metadata is None):
        parser.error("--csv 和 --metadata 必须一起使用")
    try:
        report = run(args)
    except (OSError, ValueError, KeyError, csv.Error, sqlite3.Error) as error:
        parser.exit(1, f"运行失败：{error}\n")
    print(f"原始 {report['raw_rows']} 行，清洗后 {report['clean_rows']} 行，"
          f"隔离 {report['quarantine_rows']} 行。结果保存在 {args.output}")


if __name__ == "__main__":
    main()
