"""选做演示。用三期虚构收益理解净值、基准和最大回撤。"""

from itertools import accumulate
from operator import mul


def summarize(returns):
    nav = list(accumulate((1 + value for value in returns), mul, initial=1.0))
    peaks = accumulate(nav, max)
    max_drawdown = min(value / peak - 1 for value, peak in zip(nav, peaks))
    return nav, nav[-1] - 1, max_drawdown


def main():
    strategy = [0.04, -0.03, 0.02]
    benchmark = [0.02, -0.01, 0.01]
    print("虚构数据 | 相同的三个观察期 | 期初净值均为 1")
    for name, returns in (("策略", strategy), ("基准", benchmark)):
        nav, total, drawdown = summarize(returns)
        print(f"{name}净值 {[round(value, 6) for value in nav]}")
        print(f"累计收益 {total:.2%}，最大回撤 {drawdown:.2%}")
    _, strategy_total, _ = summarize(strategy)
    _, benchmark_total, _ = summarize(benchmark)
    print(f"策略减基准的累计收益差 {(strategy_total - benchmark_total) * 100:.2f} 个百分点")


if __name__ == "__main__":
    main()
