# PANDA · Portfolio Autoregressive Next Decision Architecture

当前发布方案为 **频率约束多资产 SFT + 放宽提案择时 PPO**。冻结的 ConditionalPolicy 为频率约束 SFT 提供参考组合；SFT 提出完整目标组合，PPO 决定本次执行还是继续持有。最终推理代码、两层权重、输入格式和两步调用示例在 [frequency_timing_ppo](frequency_timing_ppo/)。[训练和数据准备](frequency_timing_ppo/training/README.md) · [千户回测结果](frequency_timing_ppo/results/backtest.md)

同一批 1,000 户、209 个交易日，模型户均扣费收益率 −0.827%，同基座 SFT −2.149%，始终 HOLD −0.951%。模型户均最大回撤 16.829%，始终 HOLD 14.192%。短窗口验证未通过原晋级条件，保留各评测口径便于复核。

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
