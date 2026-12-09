# 多资产频率约束 SFT 与放宽提案择时 PPO 复现说明

模型调用见[推理说明](../README.md)。下列命令在仓库的 `frequency_timing_ppo/` 下运行，输出写入独立的 `PANDA_RUN_DIR`。设置 `PANDA_DATA_ROOT` 指向调用方拥有的模拟数据工作区。两个目录都应使用绝对路径。

## 数据与监督任务

每个 SFT 样本为一户、一交易日的 78 步五分钟专家轨迹。候选池有 10 只股票及现金。专家从当前实际持股和现金出发，比较继续持有与更换仓位。每次都用下一交易日同一时刻以前的真实五分钟路径评估扣费收益与持有期回撤。组合优化解先经冻结码本量化，再与同组旧专家候选一起按当前仓位重新估价。相同成交目标会去重；超过 HOLD 的效用改善还须覆盖 1 个基点及保留一次额度的估计价值。后者来自训练区间 600 个行情组的日内最佳机会分布。正式训练、验证和测试共用训练区间的校准分布。每次整篮子调仓成交才扣一次额度。

| SFT 分区 | 账户 | 决策点 | 专家 TRADE |
|---|---:|---:|---:|
| 提前准备的预训练分区 | 2,400 | 187,200 | 4,406 |
| 正式训练 | 10,000 | 780,000 | 14,335 |
| 验证 | 2,000 | 156,000 | 3,067 |
| 测试 | 2,000 | 156,000 | 2,622 |

该检查点以已发布的 ConditionalPolicy 为底层，训练只使用正式训练分区。训练时用 teacher forcing 输入历史专家成交。每轮遍历全部 HOLD，以有放回抽样将批次中的 TRADE 提至约四分之一。损失为动作二分类交叉熵，加上专家 TRADE 样本按有效字段数归一的组合码负对数似然。AdamW 学习率 0.0003、权重衰减 0.01、梯度裁剪 1，完整训练 50 轮。用验证集动作 F1 加调仓整码命中率选择第 3 轮；测试时锁定 SFT 阈值。SFT 独立测试对无额度状态强制 HOLD。PPO 版本用余额作可见特征和奖励依据，允许在无额度时提出和采纳调仓。

私有输入目录与原实验布局如下，数据不随 Git 分发。

| `PANDA_DATA_ROOT` 下的目录 | 文件及用途 |
|---|---|
| `retail_sim_sft_rl_20261130/sft_market_diversity_v1/data/<split>/` | 原模拟账户、专家轨迹、组合码字典。重新生成频率约束标签的起点 |
| `retail_sim_sft_rl_return_20261201/market/` | `panel.npz` 和 `symbols.csv`，包含成交、可见价格与未来专家评价所用行情 |
| `retail_sft_p52_20261201/cache/` | SFT 的 `lookup.npy`、`part0.npy`、`part1.npy`，冻结行情特征 |
| `retail_sim_sft_rl_return_20261201/output/rl/<split>/` | `accounts.jsonl` 和 `trajectories.npz`，RL 场景的初始状态、日期及 1/2/5 日时长 |
| `conditional_ppo_10epochs_20261203/profiles/` | 按分区、账户顺序对齐的年度调仓事件额度 |
| `rl_readiness_latest_sft_20261203/rl_market/` | RL 的 `lookup.npy` 和 `features.npy`，冻结行情编码器的 48 维投影 |
| `frequency_sft_timing_ppo_20261208/` | 可复用 `long_validation_ids.npy` 和 `validation_market/` 的十日验证行情，亦可重新生成 |
| `retail_backtest_1000_20260101_20261031/` | 千户初始持仓、固定池、分钟成交价、决策网格及模拟用户基线 |

```bash
export PANDA_DATA_ROOT=/path/to/private/workspace
export PANDA_RUN_DIR=/path/to/new/output
python training/build_labels.py train validation test
for split in train validation test; do python training/sft.py "$split"; done
python training/sft.py fit --epochs 50
```

`build_labels.py` 在写出轨迹前逐步核对股票股数、现金、手续费、组合权重与额度。训练最佳状态写入 `$PANDA_RUN_DIR/run/selected.pt`。已发布的 PPO 实验固定使用随仓库提供的 `sft.pt`，以保证训练时的提案分布与报告一致。[SFT 测试结果](../results/sft_test.json)

## 择时 PPO

放宽 SFT 的阈值后，SFT 仍然生成完整的目标组合。保留原 33→48→1 择时网络，新增 33→32→2 的修正层，分别给原阈值内的机会和新增机会输出执行 logit 修正值。新增机会的初始执行 logit 另减 2。PPO 只更新修正层。训练用 `initial_timing.pt` 初始化原择时网络，最终推理用 `timing.pt` 加载两层。

训练区间为 2025 年 6–10 月，8,133 个账户一次性随机切成三个不重叠的批次。每批按账户分两卡采样。每个账户至多在一处可行提案分叉，一条路径立刻执行，另一条路径在该时刻等待。后续各按自己的持仓和已成交历史推进，两支共享随机数。取终点效用差估计该次调仓的优势。三批分别取得 688、731、728 对有效分叉。[各批汇总](../results/ppo_updates.json)

设 R 为本策略相对同账户始终 HOLD 的期末净收益差，D 为本策略超出个人回撤上限的幅度减去 HOLD 的对应幅度，E 为轨迹内实际调仓数，B 为期初剩余额度按轨迹天数与年度剩余交易日折算的参考次数，O 为本段新增的年度超额成交数。训练用效用为

```text
2 × R − D − 0.001 × max(E − B, 0) − 0.005 × O
```

收益已扣除单边 5 bp 交易费。短期验证和测试将 R 的系数恢复为 1；209 日回测另报区间净收益、最大回撤和区间综合效用。每批优势乘 100、裁剪到 [−10,10] 再缩放，执行与等待均进入 PPO 目标。AdamW 学习率 0.002，每批更新 6 遍，重要性比值裁剪至 [0.8,1.2]，KL 惩罚系数 0.02，梯度裁剪 1。

以下命令各自启动独立进程。两张 GPU 完成各自分片后再合并更新。已有验证缓存时可跳过第一行的重建。

```bash
set -e
python training/validation_market.py
for k in 1 2 3; do
  CUDA_VISIBLE_DEVICES=0 python training/ppo.py collect "$k" 0 & p0=$!
  CUDA_VISIBLE_DEVICES=1 python training/ppo.py collect "$k" 1 & p1=$!
  wait "$p0"
  wait "$p1"
  python training/ppo.py update "$k"
done
for split in validation test; do
  CUDA_VISIBLE_DEVICES=0 python training/ppo.py evaluate "$split" 0 & p0=$!
  CUDA_VISIBLE_DEVICES=1 python training/ppo.py evaluate "$split" 1 & p1=$!
  wait "$p0"
  wait "$p1"
  python training/ppo.py summarize "$split"
done
python training/ppo.py export
```

`validation_market.py` 读取本地已安装的 Kronos 权重，输出到本次运行目录。原预先指定的第 3 批在 2025 年 11–12 月的 124 户十日验证上未通过原择时版晋级条件。随后按指定要求单独做千户回测。在 2026 年 2,000 户短测试上的净收益、效用和超额交易，与千户连续回测分开统计。[验证条件及结果](../results/selection.json) · [短测试](../results/ppo_test.json)

## 千户回放

以下入口复现随仓库提交的两层权重。每个模拟账户连续运行 209 个交易日，每步采用决策后一分钟的成交价；执行后将实际成交写回因果历史，重复目标去重，执行层允许超出年度额度。回测需要私有工作区中的千户数据、`retail_sft_p52_20261201/gate_v2/multicomponent/account_open_v1/ar_generator/replay_market.npy` 以及同基座 SFT 已归档的 `conditional_frequency_sft_20261208/backtest1000_no_quota_gate/{accounts,daily}.csv`。后者供对账和同户比较使用。

```bash
CUDA_VISIBLE_DEVICES=0 python training/replay_accounts.py 0 500 & p0=$!
CUDA_VISIBLE_DEVICES=1 python training/replay_accounts.py 500 1000 & p1=$!
wait "$p0"
wait "$p1"
python training/audit_backtest.py
```

结果落在 `$PANDA_RUN_DIR/backtest/`。对账程序独立按股数和现金重新计算净值、费用及回撤，再比较 SFT、PPO、模拟用户和始终 HOLD。[公开汇总](../results/backtest.json)
