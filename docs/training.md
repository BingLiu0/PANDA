# Tokenizer、SFT 与 PPO

## 一个决策位置如何表示一个组合

每一步输出 HOLD 或 TRADE。HOLD 沿用当前股数和现金。TRADE 携带一个完整组合码。Tokenizer 把股票位置表示为该账户候选池的相对位置，现金排在最后。先按正权重降序排列，再记录正权重成分数、有序位置的排列排名、以及多个残差量化索引。排名按 65,536 进制拆为整数，形状码每级 256 个取值。支持集按码精确恢复，正权重按冻结码本近似重建。单股满仓和全现金属于不同的单成分码。一个组合占用时间序列的一个决策位置，内部可含多个整数字段。

训练和推理为高效查表，把“有序位置、前四个形状码、后四个形状码”打包为三个整数。组合在模型排序空间与账户原股票池间有明确的逆映射。解码时必须传入与编码一致的候选池顺序。[编码实现](../tokenizer/joint_codec.py) · [权重量化](../tokenizer/shape_rvq.py) · [位置映射](../model/prepare.py)

部署和重新训练策略均使用 `tokenizer/frozen/`。其中的 `selection.json` 指定每种正权重数量对应的变换、级数和码本，`frozen.json` 列出校验值。若需重新拟合 Tokenizer，入口为 `python tokenizer/train_shape_protocol.py --data <私有Tokenizer样本目录> --out <新目录>`。它分持仓数训练残差码本，在校准集上选变换和级数。替换冻结码本会改变既有模型的动作语义，需要联动训练模型并重新验收。

## SFT

当前模型从最近 32 根五分钟线提取 11 项市场特征，与每只候选股票的当前权重组合。10 只股票形成 120 项特征，加现金、时段、持仓与交易间隔等共 133 项。历史输入取过去 64 个决策步内最近最多 8 个 TRADE 组合。空历史用掩码处理。HOLD 期间账户继续按行情估值。

常用整码分支在训练频率最高的至多 4,096 个组合码与历史复制之间选择。开放分支预测成分数、股票和现金的位置，再预测权重模板或连续权重并量化。两个分支都预测是否调仓。融合时按 1 项、2 项、3 项及以上成分各取候选，再用验证集锁定的偏置与门控阈值选最终组合。

使用 Linux、CUDA 和 PyTorch。训练服务器的模型环境为 Python 3.10、NumPy 2.2.5、SciPy 1.15.3、PyTorch 2.5.1+cu124。专家求解器调用该 SciPy 版本的 HiGHS 接口。安装匹配硬件的 CUDA 版 PyTorch 后安装 `requirements-train.txt`。准备数据后，新训练使用单独的检查点目录。

```bash
export PANDA_DATA_ROOT=/path/to/private/workspace
export PANDA_SFT_CHECKPOINTS="$PANDA_DATA_ROOT/trained_heads"
python model/experiment.py new closed
python model/experiment.py new open
python model/hybrid.py new
```

两个分支可分别在不同 GPU 上并行训练，融合需要两者均完成。两者使用 AdamW、学习率 0.0005、权重衰减 0.025、最大梯度范数 1。每个自然批次最多 384 个市场场景时点，额外在三档成分数的专家 TRADE 中各抽 32 个样本。门控在自然样本上学习。每轮在固定验证子集上测专家 TRADE 的严格整码准确率，连续两轮未改善则学习率减半，连续五轮未改善则早停，最多 20 轮。融合在一部分验证日期上校准，另一部分验证日期用于复核。

## PPO

冻结两个 SFT 候选头，每个状态提供最多六个分支候选，并显式补充十种单股满仓和全现金。相同组合去重后，策略分别学习 HOLD/TRADE 门控、调仓候选排序，以及状态价值。模型额外接收 9 项个人约束和状态特征，包括回撤预算、当前及历史最大回撤、频率预算、已用和剩余额度、频率相位、剩余期限。训练随机采样动作；评估先判断门控，再取调仓条件概率最高的组合。

训练使用两张 GPU 和同步梯度。每卡最多 128 个并行账户，每条轨迹走完 1/2/5 天。每批轨迹做两遍 PPO 更新，每卡每个优化 minibatch 最多 2,048 个决策。学习率 0.0002、折扣 1、GAE 0.97、概率比裁剪 0.2、熵系数 0.001。环境逐步计算累计效用差，整条轨迹的分步奖励与终局奖励对应。每轮在 2,000 个自然验证账户上评估，按相对 HOLD 的平均净效用选择检查点，训练前的初始策略也参与选择。最后一次评估使用独立测试集。

```bash
# 使用仓库内的 SFT 权重进行 PPO 训练
unset PANDA_SFT_CHECKPOINTS
export PANDA_DATA_ROOT=/path/to/private/workspace
torchrun --standalone --nproc-per-node=2 model/uncapped_train.py \
  --out "$PANDA_DATA_ROOT/runs/ppo" --epochs 3 --per-gpu 128
# 评估新训练得到的最佳模型
torchrun --standalone --nproc-per-node=2 model/evaluate.py \
  --checkpoint "$PANDA_DATA_ROOT/runs/ppo/best.pt" --split test
```

中断恢复时，对同一输出目录运行相同训练命令并加 `--resume`。若要基于自己的 SFT 权重训练或评估，设置 `PANDA_SFT_CHECKPOINTS` 指向对应两分支及融合参数目录。每份 PPO 权重依赖生成它的 SFT 版本和冻结码本。

## 100 户连续回测

`python model/backtest_sft.py --input <私有回测目录> --out <结果目录>` 加载 SFT 融合模型。输入为同一批账户的 `accounts.jsonl`、含预热日的 `market.npz` 和含模拟用户与 HOLD 净值的 `decision_grid.npz`。每次按策略输出更新持仓，再以成交后的实际账户预测下一步。输出逐次调仓信号及其组合码、每日净值、逐户指标和汇总。PPO 的独立测试使用前述 `model/evaluate.py` 和个人预算特征。
