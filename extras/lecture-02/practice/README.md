# 量化番外第 2 讲练习

这份练习对应《Quant-for-babies》番外第 2 讲，包含练习清单和一套可复现的参考实现。原课件的习题和课后任务见 [上游课程](https://github.com/ThreshoLdnnis/Quant-for-babies/blob/main/extras/lecture-02/index.html#L325)。

## 上游可以直接用的代码

| 文件 | 怎么用 |
| --- | --- |
| `extras/lecture-02/lab.py` | 必做离线实验。已经实现造模拟行情、清洗、计算特征、建 SQLite、查询及验证。原样运行可得到 81 条原始记录、73 条有效记录、8 条隔离记录。 |
| `extras/lecture-02/requirements.txt` | 直接安装对应的 Python 依赖。 |
| `extras/lecture-02/collect_akshare.py` | 上游的选做联网采集脚本。直接运行可保存一只股票的原始价及后复权价 CSV、采集时间、单位和哈希。将其生成的目录交给下文的 `--akshare`。 |

`lab.py` 生成的 `queries.sql`、`sql_results.json` 和课件的折叠答案可以用来对照。上游运行命令见 [第 2 讲运行说明](https://github.com/ThreshoLdnnis/Quant-for-babies/tree/main/extras/lecture-02)。如果使用 `CNN_research` 的本地副本，其中同名 `collect_akshare.py` 读取本地 Parquet，输出缺少成交量和成交额。做完整清洗练习需使用包含这两个字段的输入。

## 自己动手写的部分

建议按下面顺序做，完成后再看 [Python 参考实现](lecture02.py)、[建表 SQL](schema.sql) 和 [查询 SQL](queries.sql)。参考实现已写完，复写时可以逐项勾选。

- [ ] **Python 读入与留档**。按字符串读股票代码以保留前导零，记录来源、采集时间、接口版本、原始价口径、单位和输入 SHA-256。
- [ ] **Python 清洗**。排序并检查 `(symbol, trade_date)`，区分完全重复与冲突重复，隔离坏日期、缺失或非数字字段、非法 OHLC 和负成交量，保留原始行号和原因。
- [ ] **Python 特征**。按股票和日期排序，使用 `groupby`、`shift` 和 `rolling` 算相邻有效观测的价格收益与 5／20 期均线。保留各只股票首条收益和不足窗口的空值。
- [ ] **SQLite 建表和导入**。建 `prices` 和 `securities`，设组合主键，参数化导入。可用基础查询和 `GROUP BY` 查看覆盖区间、记录数及汇总值。
- [ ] **SQL 练习 2**。从行情表 `LEFT JOIN` 证券说明，列出缺少名称的代码，并比较连接前后的行情行数。
- [ ] **SQL 练习 3**。用 `ROW_NUMBER` 取每只股票最新一条行情，让日期与收盘价来自同一行。独立计算 `MAX(trade_date)` 和 `MAX(close)` 时，这两个最大值可能来自不同的行。
- [ ] **Python + SQL 练习 4**。独立实现 SQL `LAG` 和 pandas `shift`，按代码和日期一对一连接，核对键集合、空值位置及有效结果。遇到日期缺口时，把它表述为相邻观测价格收益。

练习 1 需要用文字说明表粒度、组合主键、价格口径和首条收益。课后交付还包括原始数据、清洗及隔离表、质量报告、数据库及复现步骤。课程的真实采集若遇到数据源错误，可以保留错误记录并交离线结果。

## 运行参考实现

需要 Python 3.10 或以上，SQLite 3.25 或以上。在包含 `lecture02.py` 的本目录运行。

用 Spyder 打开 `lecture02.py` 按 F5，默认运行模拟数据，并自动选一个新的 `work/` 子目录。带参数运行时可以控制输入及输出路径。

```sh
python -m pip install -r requirements.txt
python lecture02.py --demo --output work/demo
```

参考实现内置的演示输入有 50 条虚构记录，预期保留 43 条，隔离 7 条。交易日期来自教学工作日序列。输出包含原始快照、清洗行情、隔离记录、特征表、`research.sqlite`、按查询导出的 CSV 和 `quality_report.json`。质量报告里的原因计数允许一行同时命中多种异常，用 `quarantine_rows` 对账。每次重跑请使用一个新的 `--output` 目录。

完全重复的记录只保留最先出现的副本供清洗。同一有效主键的不同记录全部隔离，并保留其中可识别的数据问题。即使所有行情都被隔离，也会保存原始快照及质量报告。重复表头、行列数不一致等 CSV 结构问题需要先修正，程序会报告出错行或表头。

使用上游 AkShare 脚本生成的快照目录时，程序验证清单及原始价文件的 SHA-256，然后将成交量从手换算为股。

```sh
python lecture02.py --akshare /path/to/pingan-snapshot-01 --output work/market
```

也可用本地 UTF-8 原始价 CSV。要求列名为 `symbol,trade_date,open,high,low,close,volume,amount`，日期为 `YYYY-MM-DD`。`--metadata` 指向描述这份实际输入的 JSON，必填 `data_kind`（`market` 或 `simulated`）、`source`、`price_basis`（`raw`）、`volume_unit`（`share` 或 `lot`）、`amount_unit`（`CNY`）。真实行情还要填 `collected_at` 和 `source_version`。可附 `symbol,name` 两列的证券说明 CSV。

```sh
python lecture02.py --csv /path/to/prices.csv --metadata /path/to/source.json --securities /path/to/names.csv --output work/local
```

均线按每只股票最近 5／20 条有效观测计算。当日收盘相关特征在收盘后可得。原始价的观测收益不计分红、交易成本或停牌期间的逐日收益。处理真实数据时请保留来源许可和采集失败记录，将数据和生成物存放在 `work/`。
