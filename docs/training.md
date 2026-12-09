# Tokenizer、SFT 与 PPO

[当前多资产 SFT 与放宽提案 PPO 训练](../frequency_timing_ppo/training/README.md)

## 一个决策位置如何表示一个组合

每一步输出 HOLD 或 TRADE。HOLD 沿用当前股数和现金。TRADE 携带一个完整组合码。Tokenizer 把股票位置表示为该账户候选池的相对位置，现金排在最后。先按正权重降序排列，再记录正权重成分数、有序位置的排列排名、以及多个残差量化索引。排名按 65,536 进制拆为整数，形状码每级 256 个取值。支持集按码精确恢复，正权重按冻结码本近似重建。单股满仓和全现金属于不同的单成分码。一个组合占用时间序列的一个决策位置，内部可含多个整数字段。

训练和推理为高效查表，把“有序位置、前四个形状码、后四个形状码”打包为三个整数。组合在模型排序空间与账户原股票池间有明确的逆映射。解码时必须传入与编码一致的候选池顺序。[编码实现](../tokenizer/joint_codec.py) · [权重量化](../tokenizer/shape_rvq.py) · [位置映射](../model/prepare.py)

部署和重新训练策略均使用 `tokenizer/frozen/`。其中的 `selection.json` 指定每种正权重数量对应的变换、级数和码本，`frozen.json` 列出校验值。若需重新拟合 Tokenizer，入口为 `python tokenizer/train_shape_protocol.py --data <私有Tokenizer样本目录> --out <新目录>`。它分持仓数训练残差码本，在校准集上选变换和级数。替换冻结码本会改变既有模型的动作语义，需要联动训练模型并重新验收。

## ConditionalPolicy

SFT 在专家轨迹上采用 teacher forcing。模型对每个决策先估计调仓动作，再按预测的正权重成分数路由到相应组合字段。验证集锁定各组路由和动作阈值；测试时固定。模型以经过市场编码的每股 59 维特征、当前组合、历史动作、历史码和执行权重为输入。发布树保留原有相对路径，使各层初始化可按训练时的引用恢复。运行入口、验证命令及独立测试结果见[项目首页](../README.md)。

## 历史 PPO 实验

仓库保留该实验的策略更新代码、PPO 权重及测试结果。其 SFT 底座和当前策略使用不同的动作分布。复现这项历史 RL 实验时，在有 Git 历史的克隆中执行以下命令，从对应提交运行完整配置。

```bash
git worktree add --detach ../PANDA-ppo-reproduction 290277d4ee22962bbc38b499c93cdd8898ede4f6
cd ../PANDA-ppo-reproduction
export PANDA_DATA_ROOT=/path/to/private/workspace
torchrun --standalone --nproc-per-node=2 model/evaluate.py --split test
```

若从当前工作树调用历史 PPO 入口，可将 `PANDA_PPO_BASE_ROOT` 指向上述复现工作树的根目录，底层 SFT 权重默认从该目录读取。
