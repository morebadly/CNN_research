"""第 3 讲参考实现。计算三个因子并输出可复算的工程包。"""

from __future__ import annotations

import argparse
from pathlib import Path
from runpy import run_path
from uuid import uuid4

from matplotlib.figure import Figure
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
KEY = ["symbol", "trade_date"]
DIRECTIONS = {"mom20": 1, "vol20": -1, "turn20": -1}
FACTORS = list(DIRECTIONS)
MIN_STOCKS = 5


def momentum20(close: pd.Series) -> pd.Series:
    """One symbol on the complete calendar. Require 21 valid adjusted prices."""
    return (close / close.shift(20) - 1).where(close.rolling(21).count().eq(21))


def volatility20(close: pd.Series) -> pd.Series:
    """20 adjacent daily returns, with no filling and sample standard deviation."""
    return (close / close.shift(1) - 1).rolling(20, min_periods=20).std(ddof=1)


def turnover20(turnover: pd.Series) -> pd.Series:
    """20 valid daily turnover ratios, expressed as decimals."""
    return turnover.rolling(20, min_periods=20).mean()


def factor_panel(raw: pd.DataFrame, calendar: pd.DatetimeIndex, symbols: list[str]) -> pd.DataFrame:
    quotes = raw[KEY + ["adj_close", "turnover_rate"]].copy()
    quotes["trade_date"] = pd.to_datetime(quotes["trade_date"])
    grid = pd.MultiIndex.from_product([symbols, calendar], names=KEY)
    observed = quotes.set_index(KEY)
    if not observed.index.is_unique:
        raise ValueError("股票与日期组合键重复")
    if not observed.index.isin(grid).all():
        raise ValueError("行情键超出声明的日期或股票范围")
    for column in ("adj_close", "turnover_rate"):
        observed[column] = pd.to_numeric(observed[column], errors="raise")
        if not np.isfinite(observed[column].dropna()).all():
            raise ValueError(f"{column} 存在非有限值")
    if observed["adj_close"].le(0).any() or observed["turnover_rate"].lt(0).any():
        raise ValueError("调整收盘价须为正，换手率须为非负")
    panel = observed.reindex(grid).reset_index()
    grouped = panel.groupby("symbol", sort=False)
    panel["mom20"] = grouped["adj_close"].transform(momentum20)
    panel["vol20"] = grouped["adj_close"].transform(volatility20)
    panel["turn20"] = grouped["turnover_rate"].transform(turnover20)
    panel["trade_date"] = panel["trade_date"].dt.strftime("%Y-%m-%d")
    return panel


def process_cross_sections(panel: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    result = panel.copy()
    common = np.isfinite(result[FACTORS]).all(axis=1)
    result["common_valid"] = common
    result["cross_section_n"] = common.groupby(result["trade_date"]).transform("sum")
    for factor in FACTORS:
        for suffix in ("clip", "z", "score"):
            result[f"{factor}_{suffix}"] = np.nan

    audit = []
    for date, section in result.groupby("trade_date"):
        members = section.loc[section["common_valid"]]
        for factor, direction in DIRECTIONS.items():
            values = members[factor]
            median = values.median() if len(values) else np.nan
            mad = (values - median).abs().median() if len(values) else np.nan
            low, high = median - 3 * mad, median + 3 * mad
            status, n_clipped, mean, std = "insufficient_n", 0, np.nan, np.nan
            if len(values) >= MIN_STOCKS:
                clipped = values.clip(low, high) if mad > 0 else values
                result.loc[members.index, f"{factor}_clip"] = clipped
                n_clipped = int(clipped.ne(values).sum())
                mean = clipped.mean()
                std = clipped.std(ddof=0) if clipped.nunique() > 1 else 0.0
                status = "zero_std"
                if std > 0:
                    z = (clipped - mean) / std
                    result.loc[members.index, f"{factor}_z"] = z
                    result.loc[members.index, f"{factor}_score"] = direction * z
                    status = "ok"
            audit.append({"trade_date": date, "factor": factor, "n": len(values),
                          "median": median, "mad": mad, "mad_zero": mad == 0,
                          "lower": low, "upper": high, "n_clipped": n_clipped,
                          "mean_clip": mean, "std_clip": std, "status": status})
    return result, pd.DataFrame(audit)


def plot_distributions(processed: pd.DataFrame, output: Path) -> tuple[str, int]:
    date = processed.loc[processed["cross_section_n"].ge(MIN_STOCKS), "trade_date"].max()
    section = processed.loc[processed["trade_date"].eq(date) & processed["common_valid"]]
    fig = Figure(figsize=(11, 8), layout="constrained")
    axes = fig.subplots(3, 3)
    for row, factor in enumerate(FACTORS):
        raw, clipped, z = section[factor], section[f"{factor}_clip"], section[f"{factor}_z"].dropna()
        bins = np.histogram_bin_edges(raw, bins=7)
        axes[row, 0].hist(raw, bins=bins, color="#1d4e89")
        axes[row, 1].hist(clipped, bins=bins, color="#1b998b")
        axes[row, 2].hist(z, bins=7, color="#c65d21")
        axes[row, 0].set_ylabel(factor.upper() + " count")
        axes[row, 1].sharex(axes[row, 0])
        axes[row, 1].sharey(axes[row, 0])
    for axis, stage in zip(axes[0], ("Raw", "MAD clipped", "Z-score")):
        axis.set_title(stage)
    fig.suptitle(f"Simulated factor distributions | {date} | common stocks: {len(section)}")
    fig.savefig(output / "factor_distributions.png", dpi=160)
    return date, len(section)


def run(output: Path) -> None:
    course = run_path(str(HERE.parent / "factor_lab.py"))
    raw, calendar = course["make_teaching_data"]()
    symbols = course["UNIVERSE"]
    panel = factor_panel(raw, calendar, symbols)
    processed, audit = process_cross_sections(panel)
    official = course["compute_factors"](raw, calendar, symbols)
    official_processed, _ = course["preprocess_factors"](official)
    score_columns = FACTORS + [f"{factor}_{stage}" for factor in FACTORS for stage in ("clip", "z", "score")]
    pd.testing.assert_frame_equal(
        processed.set_index(KEY)[score_columns].sort_index(),
        official_processed.set_index(KEY)[score_columns].sort_index(),
        check_index_type=False, check_dtype=False, rtol=1e-10, atol=1e-12,
    )
    output.mkdir(parents=True)
    panel.to_csv(output / "factors_raw.csv", index=False)
    processed.to_csv(output / "factors_processed.csv", index=False)
    audit.to_csv(output / "preprocessing_audit.csv", index=False)
    definitions = course["factor_definitions"]().assign(
        input_column=["adj_close", "adj_close", "turnover_rate"],
        price_basis=["模拟调整收盘价", "模拟调整收盘价", "不适用"],
        missing_policy="满窗口有效才计算，缺失保留",
        cross_section="同日三因子共同有效的股票，至少 5 只",
        mad_rule="中位数±3倍原始MAD，MAD为零时保留原值",
        z_ddof=0,
    )
    definitions.to_csv(output / "factor_definitions.csv", index=False)
    date, count = plot_distributions(processed, output)
    (output / "quality.md").write_text(
        "# 第 3 讲质量说明\n\n"
        f"输入为 {len(raw)} 条模拟行情，补齐 {len(panel)} 个股票日期格。"
        " 空缺留空，满窗口才计算。因子只用当日及历史数据。\n\n"
        f"图取 {date} 的同一批 {count} 只股票。原始因子和 MAD 裁剪值共用分箱。"
        " Z-score 使用单独量尺。\n\n"
        "逐行核对三个原始因子、裁剪值、Z-score 和方向得分，均与配套实验一致。\n",
        encoding="utf-8",
    )
    print(f"第 3 讲完成 | {len(panel)} 行因子面板 | {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    run(args.output or HERE / "work" / f"factors-{uuid4().hex[:8]}")
