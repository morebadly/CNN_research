"""第 5 讲参考实现。核对选股和账本，生成模拟策略研究报告。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from runpy import run_path
from uuid import uuid4

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
FACTORS = ["mom20", "vol20", "turn20"]
STRATEGY_NAMES = {"mom20": "动量", "vol20": "低波动", "turn20": "低换手",
                  "multi": "等权三因子", "reference": "八股等权参考组合"}
SCENARIOS = {"zero": "零成本", "base": "基准成本", "high": "双倍成本"}


def recompute_targets(panel: pd.DataFrame, schedule: pd.DataFrame, targets: pd.DataFrame,
                      top_n: int) -> pd.DataFrame:
    score_cols = [f"{factor}_score" for factor in FACTORS]
    target_keys = targets.loc[targets["strategy"].eq("multi"), ["signal_date", "symbol", "target_weight"]]
    rows = []
    universe = sorted(panel["symbol"].unique())
    for date in schedule["signal_date"]:
        candidates = panel.loc[panel["trade_date"].eq(date), ["symbol", *score_cols]].dropna()
        candidates = candidates.assign(score=candidates[score_cols].mean(axis=1))
        ranked = candidates.sort_values(["score", "symbol"], ascending=[False, True])
        chosen = set(ranked.head(top_n)["symbol"]) if len(ranked) >= top_n else set()
        for symbol in universe:
            rows.append((date, symbol, 1 / top_n if symbol in chosen else 0.0))
    checks = pd.DataFrame(rows, columns=["signal_date", "symbol", "recomputed_weight"])
    checks = checks.merge(target_keys, on=["signal_date", "symbol"], how="outer",
                          indicator=True, validate="one_to_one")
    if not checks["_merge"].eq("both").all():
        raise ValueError("原账本目标未覆盖完整的信号日及股票集合")
    np.testing.assert_allclose(checks["recomputed_weight"], checks["target_weight"], atol=1e-12)
    return checks.drop(columns="_merge")


def audit_ledger(lab: Path, config: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    initial_cash = config["initial_cash"]
    rates = config["costs"]["base"]
    orders = pd.read_csv(lab / "multi_base_orders.csv")
    trades = pd.read_csv(lab / "multi_base_trades.csv")
    daily = pd.read_csv(lab / "multi_base_daily.csv")
    market = pd.read_csv(lab / "execution_market_simulated.csv")
    order_key = ["signal_date", "trade_date", "symbol", "side"]
    ledger = orders.merge(trades, on=order_key, how="outer", validate="one_to_one", indicator=True)
    if ledger["_merge"].eq("right_only").any():
        raise ValueError("成交记录必须有对应订单")
    np.testing.assert_array_equal(ledger["filled_quantity"], ledger["quantity"].fillna(0))

    daily_key = ["trade_date", "symbol"]
    fills = trades.merge(market[daily_key + ["open_quote"]], on=daily_key,
                         suffixes=("", "_market"), validate="many_to_one", how="left")
    buy = fills["side"].eq("buy")
    direction = np.where(buy, 1, -1)
    execution_price = fills["open_quote_market"] * (1 + direction * rates["slippage"])
    notional = fills["quantity"] * execution_price
    commission = notional * rates["commission"]
    sell_tax = notional.where(~buy, 0) * rates["sell_tax"]
    slippage = fills["quantity"] * (execution_price - fills["open_quote_market"]).abs()
    cash_delta = -direction * notional - commission - sell_tax
    for expected, column in ((execution_price, "execution_price"), (notional, "executed_notional"),
                             (commission, "commission"), (sell_tax, "sell_tax"),
                             (slippage, "slippage_cost"), (initial_cash + cash_delta.cumsum(), "cash_after")):
        np.testing.assert_allclose(expected, fills[column], rtol=1e-12, atol=1e-8, equal_nan=False)

    market_by_key = market.set_index(daily_key).sort_index()
    actual_holdings = pd.read_csv(lab / "multi_base_holdings.csv").set_index(daily_key).sort_index()
    pd.testing.assert_index_equal(market_by_key.index, actual_holdings.index)
    quantity_delta = fills.assign(delta=direction * fills["quantity"]).groupby(daily_key)["delta"].sum()
    quantity = quantity_delta.reindex(market_by_key.index, fill_value=0).groupby(level="symbol").cumsum()
    np.testing.assert_array_equal(quantity, actual_holdings["quantity"])
    close_mark = market_by_key["close_raw"].groupby(level="symbol").ffill()
    holding_value = (quantity * close_mark).where(quantity.ne(0), 0)
    np.testing.assert_allclose(holding_value, actual_holdings["market_value"], rtol=1e-12, equal_nan=False)

    account = daily.set_index("trade_date")
    daily_delta = cash_delta.groupby(fills["trade_date"]).sum().reindex(account.index, fill_value=0)
    cash = initial_cash + daily_delta.cumsum()
    independently_valued = holding_value.groupby(level="trade_date").sum().reindex(account.index)
    equity = cash + independently_valued
    nav = equity / initial_cash
    drawdown = nav.div(nav.cummax().clip(lower=1)).sub(1)
    for expected, column in ((cash, "cash"), (independently_valued, "holding_value"),
                             (equity, "equity"), (nav, "nav"), (drawdown, "drawdown")):
        np.testing.assert_allclose(expected, account[column], rtol=1e-12, atol=1e-8, equal_nan=False)

    weights = pd.read_csv(lab / "multi_base_weights.csv")
    weights["cash_after_open"] = (weights["after_weight"] * weights["after_trade_equity"]).where(
        weights["symbol"].eq("CASH"))
    opening_cash = weights.loc[weights["symbol"].eq("CASH")].set_index("trade_date")["cash_after_open"]
    np.testing.assert_allclose(opening_cash, cash.reindex(opening_cash.index), rtol=1e-12, atol=1e-8,
                               equal_nan=False)
    order_status = orders.groupby(["trade_date", "symbol"], as_index=False).agg(
        requested_quantity=("requested_quantity", lambda values: values.sum(min_count=1)),
        filled_quantity=("filled_quantity", "sum"),
        order_status=("status", " / ".join),
    )
    weights = weights.merge(order_status, on=["trade_date", "symbol"], how="left", validate="one_to_one")
    weights = weights.merge(daily[["trade_date", "cash"]].rename(columns={"cash": "cash_at_close"}),
                            on="trade_date", validate="many_to_one")
    return ledger.drop(columns="_merge"), weights


def write_report(output: Path, command: str, summary: dict, schedule: pd.DataFrame,
                 metrics: pd.DataFrame, ledger: pd.DataFrame) -> None:
    baseline = metrics.loc[metrics["scenario"].eq("base")].set_index("strategy")
    multi_cases = metrics.loc[metrics["strategy"].eq("multi")].set_index("scenario")
    multi = baseline.loc["multi"]
    reference = baseline.loc["reference"]
    singles = "、".join(f"{STRATEGY_NAMES[factor]} {baseline.at[factor, 'total_return']:.2%}"
                       for factor in FACTORS)
    difference = multi["total_return"] - reference["total_return"]
    cost_gap = multi_cases.at["base", "total_return"] - multi_cases.at["zero", "total_return"]
    filled_order = ledger.loc[ledger["filled_quantity"].gt(0)].iloc[0]
    blocked_order = ledger.loc[ledger["filled_quantity"].eq(0)].iloc[0]
    unfilled = int(ledger["filled_quantity"].eq(0).sum())
    cfg = summary["config"]
    base_cost = cfg["costs"]["base"]
    rules = ["# 第 5 讲 · 模拟策略研究", "",
             f"模拟区间 {summary['start_date']} 至 {summary['end_date']}，8 只虚构股票。", "",
             "## 冻结策略定义", "", "| 项目 | 设置 |", "| --- | --- |",
             "| 因子 | 动量正向、波动与换手反向，三个方向得分各占 1/3 |",
             f"| 选股 | 三因子共同有效，按总分选前 {cfg['top_n']}，同分按代码升序，目标等权 |",
             f"| 账户 | 初始 {cfg['initial_cash']:,.0f} 元，只做多，整手 {cfg['lot_size']} 股 |",
             "| 时间和成交 | 模拟月末收盘定目标，下一个模拟交易日开盘执行，先卖后买 |",
             f"| 基准成本 | 佣金 {base_cost['commission']:.2%}，卖出税 {base_cost['sell_tax']:.2%}，"
             f"滑点 {base_cost['slippage']:.2%}。均为教学参数 |",
             "| 对照 | 三个单因子及八股等权组合，使用相同执行、成本和估值规则 |", "",
             "## 信号与执行", "", "| 信号日收盘 | 执行日开盘 | 状态 |", "| --- | --- | --- |"]
    for event in schedule.itertuples(index=False):
        execution = event.execution_date if pd.notna(event.execution_date) else "无"
        status = "月末调仓" if pd.notna(event.execution_date) else "不完整月末审计"
        rules.append(f"| {event.signal_date} | {execution} | {status} |")
    rules += ["", "[全部目标权重核对](target_check.csv) · [目标、成交后权重和现金](weight_cash_audit.csv)", "",
              "## 订单与成交", "",
              f"信号日 {filled_order.signal_date} 为 {filled_order.symbol} 生成 `{filled_order.side}` 订单。"
              f"次开盘 {filled_order.trade_date} 申请 {filled_order.requested_quantity:,.0f} 股，"
              f"实际成交 {filled_order.filled_quantity:,.0f} 股，成交价 {filled_order.execution_price:.4f} 元，"
              f"佣金 {filled_order.commission:.2f} 元，成交后现金 {filled_order.cash_after:,.2f} 元。", "",
              f"{blocked_order.trade_date} 的 {blocked_order.symbol} 记录成交 0 股，"
              f"账本状态为 `{blocked_order.status}`。详情见 [订单与成交核对](order_trade_audit.csv)。", "",
              "## 组合结果", "", "| 基准成本方案 | 累计收益 | 最大回撤 | 总费用（元） |",
              "| --- | ---: | ---: | ---: |"]
    for strategy, row in baseline.iterrows():
        rules.append(f"| {STRATEGY_NAMES[strategy]} | {row.total_return:.2%} | {row.max_drawdown:.2%} | {row.total_trade_cost:,.2f} |")
    rules += ["", "| 多因子成本情景 | 累计收益 | 最大回撤 | 总费用（元） |",
              "| --- | ---: | ---: | ---: |"]
    for scenario, row in multi_cases.iterrows():
        rules.append(f"| {SCENARIOS[scenario]} | {row.total_return:.2%} | {row.max_drawdown:.2%} | {row.total_trade_cost:,.2f} |")
    rules += ["", "![各策略净值](figures/nav_comparison.png)", "", "![各策略回撤](figures/drawdown.png)",
              "", "![成本敏感性](figures/cost_sensitivity.png)", "", "## 结果解释", "",
              f"基准成本下，三因子组合累计收益 {multi['total_return']:.2%}，单因子分别为{singles}。"
              f"相对八股等权组合的收益差为 {difference * 100:+.2f} 个百分点。"
              "这些差异还受持仓集中度影响，需结合回撤及持仓变化一起阅读。"
              f"基准成本相对零成本的收益差为 {cost_gap * 100:+.2f} 个百分点。"
              f"多因子基准账本有 {unfilled} 条零成交记录，价格缺失、开盘阻断或资金限制会造成目标与实际持仓不同。"
              "八只虚构股票和三次执行只展示记账、对照和费用机制。"
              "正式实证还需要独立的真实交易日历、历史股票池、复权和交易状态数据，"
              "并应在冻结规则后使用更长的验证期与测试期复核因子关系和净收益。"
              "正式报告还要列出实际换手、成交覆盖与表现较差的阶段，便于判断模拟里看到的差异能否延续。", "", "## 复现与答辩", "",
              "从仓库根目录运行。给已有运行结果另选一个输出目录。", "", "```sh", command, "```", "",
              "答辩时从一笔订单讲清信号、整手限制、成交、费用和现金变化，再任选一天用现金与持仓市值核对净值。", "",
              "[完整绩效 CSV](course_run/performance_metrics.csv) · [原讲质量审计](course_run/quality_report.json)"]
    (output / "worksheet.md").write_text("\n".join(rules) + "\n", encoding="utf-8")


def run(output: Path) -> None:
    output.mkdir(parents=True)
    lab = output / "course_run"
    course = run_path(str(HERE.parent / "backtest_lab.py"))
    course["run"](lab)
    summary = json.loads((lab / "chart_data.json").read_text(encoding="utf-8"))
    cfg = summary["config"]
    panel = pd.read_csv(lab / "factor_panel_simulated.csv")
    schedule = pd.read_csv(lab / "signal_schedule.csv")
    targets = pd.read_csv(lab / "frozen_targets.csv")
    recompute_targets(panel, schedule, targets, cfg["top_n"]).to_csv(output / "target_check.csv", index=False)
    ledger, weights = audit_ledger(lab, cfg)
    ledger.to_csv(output / "order_trade_audit.csv", index=False)
    weights.to_csv(output / "weight_cash_audit.csv", index=False)

    plotter = run_path(str(HERE.parent / "plot_backtest.py"))
    plotter["run"](lab / "chart_data.json", output / "figures")
    write_report(output, "python extras/lecture-05/practice/lecture05.py", summary,
                 schedule, pd.read_csv(lab / "performance_metrics.csv"), ledger)
    print(f"第 5 讲完成 | 15 套模拟账户 | {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    run(args.output or HERE / "work" / f"backtest-{uuid4().hex[:8]}")
