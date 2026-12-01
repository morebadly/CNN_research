"""第 4 讲参考实现。复核单因子的 Rank IC 并生成可追溯的分析表。"""

from __future__ import annotations

import argparse
from pathlib import Path
from runpy import run_path
from uuid import uuid4

from matplotlib.figure import Figure
import pandas as pd


HERE = Path(__file__).resolve().parent
FACTORS = ("mom20", "vol20", "turn20")
LABEL = "future_return_20"
MIN_PAIRS = 5


def daily_rank_ic(panel: pd.DataFrame, factor: str) -> pd.DataFrame:
    score = f"{factor}_score"
    rows = []
    for date, day in panel.groupby("trade_date", sort=True):
        pairs = day.loc[day["evaluation_common_valid"], [score, LABEL]].dropna()
        rank_ic = float("nan")
        if len(pairs) < MIN_PAIRS:
            status = "insufficient_n"
        elif pairs[score].nunique() < 2:
            status = "constant_factor"
        elif pairs[LABEL].nunique() < 2:
            status = "constant_label"
        else:
            ranks = pairs.rank(method="average")
            rank_ic = ranks[score].corr(ranks[LABEL])
            status = "ok"
        rows.append((date, len(pairs), rank_ic, status))
    daily = pd.DataFrame(rows, columns=["trade_date", "n", "rank_ic", "status"])
    valid = daily.loc[daily["status"].eq("ok"), "rank_ic"]
    running_sd = valid.expanding(2).std(ddof=1)
    daily["expanding_icir"] = valid.expanding(2).mean().div(running_sd.where(running_sd.gt(0)))
    return daily


def make_chart(daily: pd.DataFrame, factor: str, output: Path) -> None:
    dates = pd.to_datetime(daily["trade_date"])
    fig = Figure(figsize=(10, 5.3), layout="constrained")
    axes = fig.subplots(2, 1, sharex=True)
    axes[0].plot(dates, daily["rank_ic"], marker=".", color="#1d4e89")
    axes[0].axhline(0, color="#777777", linewidth=1)
    axes[0].set_ylabel("Rank IC")
    axes[1].step(dates, daily["n"], where="mid", color="#1b998b")
    axes[1].set_ylabel("Common stocks")
    axes[1].set_xlabel("Simulated observation date")
    fig.suptitle(f"{factor.upper()} | simulated data | 20-session forward price return")
    fig.savefig(output / "rank_ic.png", dpi=160)


def stat(value: float) -> str:
    return "空" if pd.isna(value) else f"{value:.4f}"


def run(output: Path, factor: str) -> None:
    output.mkdir(parents=True)
    lab = output / "course_run"
    course = run_path(str(HERE.parent / "evaluation_lab.py"))
    course["run"](lab)
    panel = pd.read_csv(lab / "labelled_panel.csv")
    daily = daily_rank_ic(panel, factor)
    official = pd.read_csv(lab / "daily_ic.csv").query("factor == @factor").reset_index(drop=True)
    checked_columns = ["trade_date", "n", "rank_ic", "status"]
    pd.testing.assert_frame_equal(daily[checked_columns], official[checked_columns],
                                  check_dtype=False, rtol=1e-12, atol=1e-12)
    daily.to_csv(output / "daily_rank_ic.csv", index=False)
    make_chart(daily, factor, output)

    quintiles = pd.read_csv(lab / "quintile_mean.csv").query("factor == @factor")
    period_quintiles = pd.read_csv(lab / "quintile_returns.csv").query("factor == @factor")
    period_quintiles.to_csv(output / "quintile_returns.csv", index=False)
    quintile_audit = pd.read_csv(lab / "quintile_audit.csv").query("factor == @factor")
    quintile_audit.to_csv(output / "quintile_audit.csv", index=False)
    splits = pd.read_csv(lab / "split_summary.csv")
    split_rows = pd.read_csv(lab / "split_rows.csv")
    crossed = split_rows["split_label_status"].eq("crosses_split_end").groupby(split_rows["split"]).sum()
    valid = daily["rank_ic"].dropna()
    sd = valid.std(ddof=1) if valid.nunique() > 1 else (0.0 if len(valid) >= 2 else float("nan"))
    icir = valid.mean() / sd if sd > 0 else float("nan")
    definition = {
        "mom20": "20 期动量的标准分，方向为正",
        "vol20": "20 期收益波动率的标准分反向，偏好低波动",
        "turn20": "20 期平均换手率的标准分反向，偏好低换手",
    }[factor]
    lines = [f"# 第 4 讲 · {factor.upper()} 单因子检验", "",
             f"模拟数据。范围 {daily['trade_date'].iloc[0]} 至 {daily['trade_date'].iloc[-1]}，"
             f"虚构股票 {panel['symbol'].nunique()} 只。因子为{definition}，于当日收盘后可得。",
             "标签使用从当日调整收盘价到 20 期后调整收盘价的价格收益，单位为小数。"
             "完整 21 个价格才生成标签，标签只用于事后评价。", "",
             f"有效 IC 日期 {len(valid)} 个，无效 {len(daily) - len(valid)} 个。"
             f"平均 IC {stat(valid.mean())}，样本标准差 {stat(sd)}，未年化 ICIR {stat(icir)}。"
             "每日共同样本数与截至各有效日期的扩展 ICIR 见 [逐期数据](daily_rank_ic.csv)。", "",
             "![Rank IC 与共同样本数](rank_ic.png)", "",
             "## 五分组", "",
             "组 1 为低分组，组 5 为高分组。单日先按组内股票等权求收益，再跨日期等权平均。"
             "并列边界无法形成五组的日期留在审计表。 [每期组收益和人数](quintile_returns.csv) · [分组审计](quintile_audit.csv)", "",
             "| 分组 | 平均 20 期未来收益（小数） | 平均每期人数 | 日期数 |", "| --- | ---: | ---: | ---: |"]
    lines.extend(f"| {row.quintile} | {row.mean_forward_return_20:.6f} | {row.mean_n_stocks:.2f} | {row.n_periods} |"
                 for row in quintiles.itertuples(index=False))
    lines += ["", "## 时间切分与跨界标签", "",
              "| 区间 | 日期范围 | 跨界标签行 | 可用因子—标签对 |", "| --- | --- | ---: | ---: |"]
    lines.extend(f"| {row.split} | {row.start_date} 至 {row.end_date} | {crossed[row.split]} | {row.usable_factor_label_rows} |"
                 for row in splits.itertuples(index=False))
    group_profiles = period_quintiles.pivot(index="trade_date", columns="quintile",
                                            values="mean_forward_return_20")
    ordered = group_profiles.diff(axis=1).iloc[:, 1:].ge(0).all(axis=1)
    uneven = ordered.index[~ordered]
    example = f"例如 {uneven[0]}。" if len(uneven) else "此样本中未观察到这类日期。"
    midpoint = len(valid) // 2
    lines += ["", "## 结果解读", "",
              f"有效期中有 {valid.gt(0).sum()} 期 IC 为正。按有效日期顺序分成两半，"
              f"平均 IC 分别为 {stat(valid.iloc[:midpoint].mean())} 和 {stat(valid.iloc[midpoint:].mean())}。"
              "两个均值可用于描述这段样本内的稳定程度。即使平均 IC 同向，也应看逐期换号和共同样本数量。"
              f"可形成五组的 {len(ordered)} 个日期中，有 {len(uneven)} 个未呈从低分到高分的非递减收益，{example}"
              "这说明用总体分组均值描述每一期会漏掉反例。"
              "相邻 20 期标签重叠，共同样本又很小，无法把有效日期视为独立样本来推断显著性。"
              "切分后的成熟样本不足，尚无法判断样本外表现。股票组的未来价格收益也没有纳入成交、换手和成本。"
              "若继续检验真实市场，应先锁定数据版本、因子方向和样本规则，再补充独立区间及可执行交易证据。", "",
              "[切分明细](course_run/split_rows.csv) · [检验审计](course_run/quality_report.json)"]
    (output / "worksheet.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"第 4 讲完成 | {factor.upper()} 有效 IC {len(valid)} 期 | {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--factor", choices=FACTORS, default="mom20")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    run(args.output or HERE / "work" / f"evaluation-{uuid4().hex[:8]}", args.factor)
