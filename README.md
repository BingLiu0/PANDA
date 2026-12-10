# PANDA · Portfolio Autoregressive Next Decision Architecture

当前发布版本为 **部分调仓 PPO＋低频账户多日收益模型**（2026-12-10）。频率约束多资产 SFT 提出组合，仓位模型决定调仓幅度，PPO 决定执行或等待。对年度调仓额度为 1–24 次的账户，模型还会在纽约时间 10:00 比较继续持有与一次分散调仓的预期扣费收益和回撤。[推理、训练和复测入口](multiday_ppo/) · [权重清单](multiday_ppo/version.json)

在 2026 年 1–10 月同一批 1,000 个模拟账户、209 个交易日的连续回测中，等权户均扣费收益率为 **+0.1294%**，上一版部分调仓 PPO 为 −0.1031%，始终 HOLD 为 −0.9514%。本版平均最大回撤为 16.18%，635 户超过个人回撤上限，0 户超过年度调仓额度。按金额统计，户均净盈亏为 −535.30 美元。[千户回测与短轨迹测试报告](multiday_ppo/results/backtest.md)

此前发布的频率约束多资产 SFT 与放宽提案择时 PPO 提供共享的行情编码与账户回放组件。[基础组件与原版结果](frequency_timing_ppo/)

## 底层 ConditionalPolicy

这一层使用 **ConditionalPolicy**。每五分钟输入可见行情、当前账户和近期已执行的组合历史，生成 HOLD 或一个完整目标组合。模型的分层权重、冻结码本、路由参数和加载代码位于 [conditional_policy](conditional_policy/)；[清单](conditional_policy/manifest.json) 记录每个发布文件的 SHA-256。

## 验证底层模型

使用 Python 3.10。文件校验仅依赖 Python 标准库；复测输出需要 Linux、CUDA 版 PyTorch 2.5.1、NumPy 2.2.5 和 SciPy 1.15.3。在仓库根目录执行：

```bash
python conditional_policy/verify.py --files-only
python conditional_policy/verify.py
```

第二条命令对 4 条各 14 步的固定输入逐位置比较动作和整码的联合哈希。输入使用已编码的行情特征。真实账户与原始行情需要另外准备。

## 底层 ConditionalPolicy 的独立测试结果

| 指标 | 结果 |
|---|---:|
| HOLD / TRADE 动作准确率 | 79.34% |
| 专家调仓召回率 | 54.26% |
| 已触发的专家调仓中，成分数预测正确率 | 45.10% |
| 全部专家调仓点的严格整码命中率 | 3.22% |

[测试明细](results/conditional_sft.json) · [Tokenizer](tokenizer/) · [数据准备](docs/data.md) · [模型与训练](docs/training.md)
