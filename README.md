# 黄金 XAUUSD 研究

当前任务是用分钟行情寻找全天可重复的独立波段。旧组合已冻结为比较基准，尚无通过实盘验证的策略。所有经验、回放和备份留在本项目。

**接手先读 [研究上下文](docs/strategies/m1_research_state.md)**，其中有账户约束、已证伪的思路和下一个实验。代码位置、对照策略和备份恢复见 [策略索引](策略/README.md)。

## 本地运行

在项目根目录使用 Python 3.10 或更新版、NumPy 和可读取 Europe/Prague 的时区数据库。Windows 缺时区数据时可安装 tzdata。行情由 Git LFS 管理，确认 `data/market` 中两份 M1 CSV 是完整行情。休市日历在 `data/ftmo_xauusd_breaks.csv`。

```powershell
python -B -X utf8 -m strategies.m1_baseline
python -B -X utf8 -m strategies.m1_reversal_response
python -B -X utf8 -m strategies.m1_window_ceiling
```

第一条从原始分钟线重算冻结信号。第二条对比四种方案的连续账户。第三条计算重叠窗口和事后可安排的互不重叠通过数。后两条会复用已生成信号，首次缺失时会自动生成。行情、休市日历或基准逻辑变更后，先重新执行第一条。结果写入 `data/learning/m1_current/`，可由代码重建，无需旧报告。

只检查本次改动相关的测试即可。举例，核对窗口衔接可运行 `python -B -X utf8 -m unittest discover -s test -p "test_m1_window_ceiling.py"`。

## 其他入口

- `main.py` 仍是独立的 [Smash Day 日线回测](docs/strategies/smash_day.md)。
- `export_mt5_m1.py` 和 `convert_mt5.py` 负责数据导出及转换。
- `strategies/gold_intraday.py` 是独立的逐分钟模拟器，和冻结组合分开维护。本项目回测不发送交易订单。
