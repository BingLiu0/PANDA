# PANDA · Portfolio Autoregressive Next Decision Architecture

PANDA 每五分钟读取可见行情、当前股票与现金权重和近期组合决策，输出 HOLD 或一个完整目标 Portfolio。此版本的 SFT 策略为 `new_hybrid`，RL 使用 PPO 学习交易门控和候选组合排序，允许任一候选股票占 100%。用户可接受的回撤与交易频率随账户一起输入策略。

| 入口 | 内容 |
|---|---|
| [tokenizer](tokenizer/) | 相对资产位置编解码、权重残差量化、已冻结的码本及训练与往返测试 |
| [model](model/) | 逐账户专家标签、SFT 两个组合候选头、融合、PPO 采样及评估 |
| [checkpoints](checkpoints/) | SFT 常用整码头、开放组合头、词表、融合参数及 PPO 最佳权重。加载 PPO 时需要整套文件 |
| [数据准备](docs/data.md) | 行情格式、模拟账户、时间切分、标签、奖励和生成命令 |
| [模型与训练](docs/training.md) | 输入输出、历史长度、训练参数、评估口径与复现命令 |
| [results](results/) | SFT、PPO 测试和 SFT 连续回测的汇总指标 |

## 快速复核

Tokenizer 的往返测试使用 NumPy 和 CPU，安装后从仓库根目录运行。

```bash
python -m unittest discover -s tokenizer -p 'test*.py'
```

评估已发布模型需要 NVIDIA GPU、CUDA 版 PyTorch，以及本地生成或已有的 RL 数据目录。该目录应包含 `market/panel.npz` 和 `output/rl/test/`。

```bash
export PANDA_DATA_ROOT=/path/to/prepared-data
torchrun --standalone --nproc-per-node=2 model/evaluate.py --split test
```

## 此版本的实测结果

| 评测 | 样本 | 结果 |
|---|---|---|
| SFT 严格整码命中 | 2,000 个测试账户，36,006 个专家调仓点 | 完整命中 1,327 次，3.69% |
| SFT 连续回测 | 100 个模拟账户，209 个交易日 | 平均扣费收益 +7.115%，平均最大回撤 27.870%，收益中位数 −0.870% |
| PPO 独立测试 | 2,000 个模拟账户，混合 1/2/5 日轨迹 | 最佳验证轮为第 3 轮。平均扣费收益 +0.1624%，相对 HOLD 收益 +0.0989 个百分点，平均最大回撤 3.4347% |

PPO 测试的交易频率超限率为 85.0%。计入频率和回撤惩罚后，相对 HOLD 的平均净效用为 −0.5518 个百分点。100 户连续回测与 2,000 户短轨迹测试使用不同模型、期限与账户，收益应分别解读。
