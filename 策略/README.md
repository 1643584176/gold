# 策略与代码索引

新研究从 [当前上下文](../docs/strategies/m1_research_state.md) 开始。运行方式见 [项目入口](../README.md)。

## 保留的比较对象

| 回放键 | 交易含义 |
| --- | --- |
| `base` | 已冻结的组合。保留时段、价格结构、历史背景、止损后再入场和按已完成交易调整入场的规则。它已包含部分早盘交易。 |
| `early` | 早盘价格相对 UTC 开盘首次越过约 0.5% 的方向为向下，下一分钟买入。原信号先到或同时到时保留原信号。 |
| `stop_bounce` | 在 early 的基础上，止损后忽略止损分钟，从后续最低收盘价反弹约日开盘价的 0.125% 再买一次。 |
| `paper_bounce` | 首次下跌只记模拟止损，若之后发生相同反弹且原单未抢先才下单。 |

新增早单最迟 UTC 05:45 或更早的清仓时点退出。交易不得重叠。后面三个方案用于对照，未选定为正式策略。

## 模块分工

| 用途 | 位置 |
| --- | --- |
| 行情、时间索引、已收盘数据截断、休市 | [m1_market](../strategies/m1_market.py)、[m1_ftmo_breaks](../strategies/m1_ftmo_breaks.py) |
| 下单、成本、止损、成交复核 | [m1_execution](../strategies/m1_execution.py) |
| 账户、风险、换户和补交易日 | [m1_accounts](../strategies/m1_accounts.py)、[m1_account_risk](../strategies/m1_account_risk.py) |
| 原信号和组合生成 | [m1_setup](../strategies/m1_setup.py)、[m1_baseline](../strategies/m1_baseline.py) |
| 连续账户与候选信号 | [m1_idle_swing](../strategies/m1_idle_swing.py)、[m1_reversal_response](../strategies/m1_reversal_response.py) |
| 全起点窗口与非重叠机会 | [m1_window_ceiling](../strategies/m1_window_ceiling.py) |

账户和报价的内部金额均为整数美分。连续账户 JSON 的键为方案、起点偏移天数、额外每盎司成本美分。各值依次为账户表、开仓日数、提前触标记录、补日交易、账户峰值和逐日净利。每户依次保存起止时间、状态、已结净利、保守峰谷回撤、最大单日亏损、最低权益和笔数。

## 本地恢复

整理前的工作区快照保存在 `archive/m1-before-reset/`，由 Git 忽略，仅在此项目本机可用。包含整理时尚未提交的改动。旧编号 01 至 65、82 套早期对照、旧测试和历史文档可在 `source.zip` 中按原路径查找。`results.zip` 保存旧报告及学习记录。两个同名 JSON 保存每个文件的 SHA-256。原始行情仍在原处，未重复打包。

如需查看旧代码，在项目内解压到独立目录，避免覆盖当前文件。

```powershell
Expand-Archive -LiteralPath archive/m1-before-reset/source.zip -DestinationPath archive/m1-before-reset/inspect-source
```

旧输出可用相同方法解压 `results.zip`。运行当前基准无需解压任何备份。
