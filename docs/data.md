# 模拟账户与行情准备

所有命令从仓库根目录执行。账户、行情、逐笔流水和生成的训练样本由使用者保存在私有数据目录。Git 中只有生成代码、模型参数与汇总指标。新建数据时选用空工作目录，生成命令会写入相应分区。

## 分区与账户

| 阶段 | 开发期 | 自然测试期 | 训练 / 验证 / 测试账户 | 每户轨迹 |
|---|---|---|---:|---|
| SFT | 2024-06-01 至 2025-05-31 | 2026-01-01 至 2026-10-31 | 10,000 / 2,000 / 2,000 | 一个完整交易日，78 次五分钟决策 |
| RL | 2025-06-01 至 2025-12-31 | 2026-01-01 至 2026-10-31 | 10,000 / 2,000 / 2,000 | 1、2 或 5 个交易日，78、156 或 390 步 |

开发期每月第 7–13 个交易日预留给验证。起点、未来持有路径与行情预热须通过分区和完整性筛选。账户独立编号，多户可共享同一市场路径。筛选完整未来行情会引入存活与可观测性偏差。对训练池做收益筛选也会提高其样本内回报，因此验收使用自然验证和测试账户。

每户 10 只候选股票，含 2 只金融、3 只科技、5 只其他行业股票，另有现金。抽取标的受原 Tokenizer 股票范围及分钟行情覆盖约束。期初资金在 1 万至 50 万美元间按对数均匀抽取。期初持股数从 0 至 10 只，占比依次为 10%、10%、20%、20%、6%、6%、6%、6%、6%、5%、5%。起点单股权重最高 49.5%。模拟用户参考策略有自己的仓位规则；SFT 专家和 RL 模型的目标都允许单股 100%。

账户固定风险档、最大回撤容忍值、年成交笔数预算、频率相位、投资风格与活跃度。零频、年 1–3 笔、年 4 笔以上和未报告四档配额为 25%、31%、36%、8%。未报告档模拟年 1–24 笔。参考策略以截至当时的波动、动量或反转信号操作，同起点 HOLD 基准保持原股数和现金，股票权重随市价漂移。

## 从私有分钟行情生成

行情准备所用依赖见 `requirements-data.txt`。模型训练使用独立 Python 环境，依赖见 `requirements-train.txt`。准备 XNYS 常规时段分钟 OHLCV 和 VWAP，输入时间字段 `t` 可解析为 UTC。每月每标的一份 CSV 或压缩 CSV，其他必需列为 `open,high,low,close,volume,vwap`。将原件放入 `$PANDA_DATA_ROOT/source/minute/<股票>/<文件>`，把实际可用文件的相对路径逐行写入 `source/available_files.txt`。复现原研究需使用相同行情版本、覆盖范围和文件清单；仅有权重无法重建市场数据。

每根五分钟线含 OHLC、成交量及成交额。成交模拟使用该区间第 2 个分钟的开价，延迟行情字段取第 4 个分钟的收价。决策时点的可见价格、模拟成交价和五分钟末估值分别保存。候选池需要连续、可成交的窗口；完整日取 78 根，每次使用最近 32 根已可见五分钟线。源时间戳、重复分钟、有效价格、成交量与极端跳变均进入检查。[行情构造](../data_prep/market_build.py)

```bash
export PANDA_DATA_ROOT=/path/to/private/workspace
python data_prep/market_build.py
for stage in sft rl; do
  for split in train validation test; do
    python data_prep/generate.py "$stage" "$split"
  done
  for trial in 1 2 3 4; do
    python data_prep/build_pool.py "$stage" "$trial" "$PANDA_DATA_ROOT/pools"
  done
done
python data_prep/assemble.py "$PANDA_DATA_ROOT" "$PANDA_DATA_ROOT/pools"
python data_prep/encode_history.py
python data_prep/sampling.py
python data_prep/audit.py
python data_prep/rl_demonstrations.py
```

`assemble.py` 读取初始训练池与四套候选池，再一次性写回各阶段训练分区。约 60% 的训练组按同组净收益和相对 HOLD 收益比较候选；RL 另比较扣罚后奖励。剩余组使用自然池。每组的日期、账户、期限固定。参考用户轨迹由当时可见信息生成。离线 RL 示范额外使用事后价格，只用于诊断可行交易。

## 最终 SFT 标签

上一步生成基础账户与轨迹。正式 SFT 使用 `model/build_expert.py` 逐账户重新求解。每个五分钟时刻，以这个账户自己的成交前持仓和现金为起点，将候选目标持有至下一交易日同一时刻，求解含手续费和五分钟路径最大金额回撤的长仓线性规划。在账户单位净值下比较量化往返后的可执行候选、池级候选和继续持有。只有调仓效用超过 HOLD 1 bp 才生成 TRADE。实际只执行当下动作，更新股数和现金，五分钟后重新规划。未来价格只参与专家评分和成交结算。

```bash
for split in train validation test; do
  python model/build_expert.py "$split" --jobs 12
  python model/prepare.py "$split"
done
python model/package_data.py
```

`model/data/<split>/joint.npz` 供两个 SFT 分支训练；`shared.npz` 含训练损失计算所需的路径与映射。`trajectories.npz` 与 `complete_codes.npz` 提供完整专家轨迹和码。基础账户和 RL 样本放在 `$PANDA_DATA_ROOT/output/{sft,rl}/{train,validation,test}/`；`accounts.jsonl` 给出账户起点、股票池和预算，`trajectories.npz` 引用市场时间段并保存参考账本。

## RL 轨迹与个人约束

RL 样本固定市场情景和账户起点，后续轨迹由策略逐步生成。训练账户中 3,334 户经历一日，2 日、5 日各 3,333 户。初始持仓、费率和市场路径决定 HOLD 基线。交易频率按实际成交股票腿数计，卖两只买一只记三笔，现金不单计。经过 d 个交易日，累计额度为 floor(频率相位 + 年笔数预算 × d / 252)。单边手续费为成交金额的 5 bp。

终局奖励等于策略扣费收益减同起点 HOLD 收益，再减回撤超过个人预算的部分和每笔超额成交的 0.001。报告的相对 HOLD 净效用还扣除 HOLD 自身的奖励，包括被动持有可能遭受的回撤超限。收益、最大回撤、超额笔数及其惩罚分别统计。每个 epoch 检查全部训练账户，按零/一/多笔额度分配 40%/30%/30% 的抽样权重用于损失；验证和测试按自然账户等权。[环境](../data_prep/environment.py) · [PPO 回放](../model/uncapped_rollout.py)
