# 番外五讲的练习与参考实现

先打开每讲的练习清单查看哪些部分可以复用、哪些要独立完成。各讲代码使用模拟数据，可离线运行。真实行情采集仍按 [第 2 讲说明](lecture-02/practice/README.md) 选做。

| 讲次 | 练习清单 | Spyder 打开后按 F5 | 默认成果 |
| --- | --- | --- | --- |
| 01 研究流程 | [思考题和参考答案](lecture-01/practice/README.md) | [lecture01.py](lecture-01/practice/lecture01.py) | 策略与基准的收益、净值和最大回撤演示。此 Python 演示为选做补充。 |
| 02 数据工程 | [Python／SQL 清单](lecture-02/practice/README.md) | [lecture02.py](lecture-02/practice/lecture02.py) | 行情清洗、隔离表、收益均线、SQLite 和查询核对。 |
| 03 因子构建 | [三因子工程清单](lecture-03/practice/README.md) | [lecture03.py](lecture-03/practice/lecture03.py) | 三个因子、定义表、处理前后图和质量说明。 |
| 04 因子检验 | [单因子检验清单](lecture-04/practice/README.md) | [lecture04.py](lecture-04/practice/lecture04.py) | 逐期 IC 和 ICIR、五分组、时间切分审计与单因子分析表。 |
| 05 策略回测 | [策略研究清单](lecture-05/practice/README.md) | [lecture05.py](lecture-05/practice/lecture05.py) | 目标、成交、持仓与现金核对，绩效对照和策略研究表。 |

在带有 pandas、SciPy 和 Matplotlib 的 Python 环境运行。Spyder 的 IPython 控制台应使用同一个环境。需要安装时可执行：

```sh
python -m pip install "pandas>=2.2,<4" "scipy>=1.11,<2" "matplotlib>=3.8,<4"
```

也可以在仓库根目录运行下面五条命令。第 1 讲在控制台打印结果。第 2 至 5 讲会在各自 `practice/work/` 下建一个新目录，控制台会打印路径。

```sh
python extras/lecture-01/practice/lecture01.py
python extras/lecture-02/practice/lecture02.py
python extras/lecture-03/practice/lecture03.py
python extras/lecture-04/practice/lecture04.py
python extras/lecture-05/practice/lecture05.py
```

第 3、4、5 讲使用原课的模拟日历和股票。第 4、5 讲的课后表需要原课程脚本，克隆仓库后按以上路径运行即可。
