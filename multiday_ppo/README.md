# 部分调仓 PPO＋低频账户多日收益模型

这是 2026-12-10 完成千户回测的版本。每五分钟输出 HOLD 或一个完整目标组合码。每个账户从自己的持仓、现金、回撤和年度调仓额度出发，下一步读取上一步的实际成交结果。1,000 户、209 日的等权户均扣费收益率 **+0.1294%**，上一版部分调仓 PPO 为 −0.1031%。按美元计算，本版户均净盈亏 −535.30 美元。平均最大回撤 16.18%，635 户超过个人回撤上限。[训练、测试与回测结果](results/backtest.md) · [同户比较](results/comparison.json) · [完整汇总指标](results/backtest.json)

## 从哪里调用

在完整仓库的 `multiday_ppo/` 目录运行。环境为 Linux、Python 3.10、CUDA 版 PyTorch 2.5.1，Python 依赖与仓库的行情前端共用。以下命令从仓库根目录开始。

```bash
python -m pip install -r frequency_timing_ppo/requirements.txt
python conditional_policy/verify.py --files-only
python multiday_ppo/release.py
python multiday_ppo/example.py
```

[可运行示例](example.py) 用合成特征推进至 10:00。已有 59 维行情特征的调用方可直接使用策略。需要从 OHLCV 与成交额生成特征时，先运行 `python frequency_timing_ppo/prepare_kronos.py` 获取固定版本的行情权重，再按行情前端约定生成 11 维技术特征和 48 维 Kronos 特征。[五分钟行情窗口与时间对齐](../frequency_timing_ppo/README.md) · [行情编码实现](../frequency_timing_ppo/bars.py)

| 组件 | 推理职责 | 发布文件 |
|---|---|---|
| 冻结的 ConditionalPolicy 和 Portfolio tokenizer | 读取行情、账户与已成交历史，提供参考码和固定码本 | [基础模型](../conditional_policy/) |
| 多资产频率约束 SFT | 结合风险、额度和当前持仓生成调仓提案 | [sft.pt](checkpoints/sft.pt) |
| 部分调仓模型 | 在向目标移动四分之一、二分之一、全部，以及减半股票敞口四种方式中选择，再编码目标 | [sizer.pt](checkpoints/sizer.pt) |
| 择时 PPO | 综合个人额度、回撤和近期执行记录，在执行、等待和延迟三个动作中决策 | [timing.pt](checkpoints/timing.pt) |
| 多日收益模型 | 估计股票相对收益，以及调仓相对 HOLD 的净收益差与效用差 | [edge.npz](checkpoints/edge.npz) · [锁定阈值](checkpoints/locked_policy.json) |

仓位模型在 64,032 个训练时点训练 50 轮，验证选中第 12 轮。部分调仓 PPO 分两批采样执行与等待的配对轨迹，分别得到 2,919 和 2,953 对有效分叉，验证选中第一批权重。本轮冻结上述组件，只重新拟合多日收益模型并选择其执行门槛。[模型权重 SHA-256](version.json) · [组合模型实现](runtime.py)

## 推理接口与成交反馈

每批账户固定行序，每户的 10 只候选股固定列序，现金放在第 11 列。同一策略实例从交易日开盘开始，跨日继续维护历史。已完成交易日的收盘价和观测标记是 `[61, 股票数]`，按从旧到新排列。当日收盘价不能进入当日特征；股票过去 20 日须有至少 18 日有效观测才能获得多日收益评分。

```python
from panda_multiday import Daily, PortfolioPolicy

daily = Daily.for_session(date, symbols, prior_closes, prior_observed)
policy = PortfolioPolicy(pools, daily)  # pools 形状为 [N, 10]
decision = policy.predict(
    market, weights, date, annual_budget, used_budget,
    max_drawdown_limit, current_drawdown, historical_max_drawdown, visible_prices,
)
# 接收实际执行回报后，再进入下一个五分钟时点。
policy.observe_fill(filled, post_weights, stock_delta_over_nav)
```

- `market` 的形状为 `[N,10,59]`。每步使用已经可见的 32 根五分钟线。`visible_prices` 为同一可见时刻的 10 只股票价格，开盘时取前收盘价。下一交易日开盘时通过 `predict(..., daily=new_daily)` 刷新历史。
- `weights` 和 `post_weights` 为 `[N,11]` 的非负权重，每行合计 1。回撤采用正的小数，例如 0.15 代表 15%。额度按整次组合调仓计数，同时买卖多只股票合计一次。
- 输出 `trade[N]`、`code[N,3]`、`target_weights[N,11]`、`supplemental[N]`。一个完整组合码由三个整数携带。HOLD 返回零码及当前权重。最后一项记录本步是否采用多日收益模型提出的调仓。
- `stock_delta_over_nav[N,10]` 为各股票本步实际净买入金额除以成交前账户净值，卖出取负。即使未成交也须反馈一次，此时 `filled=False`、十个变动额均为零，权重按实际账户估值。原实验单边费率为成交金额的 0.05%。
- 回放每交易日 78 个五分钟时槽，常规交易日从纽约时间 09:30 开始。模型比较上一实际成交目标以去除重复提案。个人回撤和额度是策略输入，执行层允许额度超支；风险指标与实际超额成交另行计数。

## 本轮训练与阈值选择

股票层把 1、5、20、60 日收益、20 日波动率以及相对近期高点的跌幅作为输入，预测 5 日及 20 日组合的未来横截面相对收益，两个期限权重分别为 35% 和 65%。账户层在同一初始组合上对比维持原仓与采纳新目标两条路径，分别拟合扣费收益差和风险调整效用差。两个账户回归按交易日期等权。收益用未来价格生成训练标签，线上预测使用当时已知的输入。[拟合代码](train.py) · [训练起止日期、样本及权重校验值](results/fit.json)

对年度额度 1–24 次的账户，纽约时间 10:00 若原 PPO 选择等待且延迟期已结束，再生成一个候选。模型从合格股票中选最多四只，以预测相对收益和波动率分配权重，结合个人回撤预算确定现金仓位，然后将当前组合向候选移动一半并通过原 tokenizer 编码、解码。保留的原有持仓也可能出现在最终组合中。只有预期扣费收益差大于零，且效用差超过 `0.75 + 0.6 / sqrt(max(剩余额度,1)) + 15 × I(剩余额度≤0)` 个百分点时才执行。阈值 0.75 由 2025 年 11–12 月两组验证轨迹选出。[候选生成与门槛](edge.py) · [验证选择记录](results/selection.json)

## 训练、短测试与千户复测

私有行情、账户场景、十日验证缓存及回测数据的目录结构见[数据准备清单](../frequency_timing_ppo/training/README.md)。多日特征还需在评测起点前提供 61 个已结束交易日的行情。千户回放依赖同一清单中注明的 `replay_market.npy`；独立对账另读取该清单中的 SFT 账户和日度基线 CSV。仓库分发模型权重、代码和汇总结果，逐户账本与行情由调用方提供。

以下命令从 `multiday_ppo/` 运行。复测发布权重只需执行第一组中的 `evaluate.py test short`。重新拟合及验证请使用新输出目录。

```bash
export PANDA_DATA_ROOT=/path/to/private/workspace
export PANDA_RUN_DIR=/path/to/new/run
python evaluate.py test short
```

```bash
python train.py
python evaluate.py validation short --refit
python evaluate.py validation ten --refit
python evaluate.py select
python evaluate.py test short --refit
```

以下命令用锁定的发布权重做千户回放。请在 Bash 中执行，两份分片均成功后再对账。逐笔成交、逐户结果与汇总写入 `$PANDA_RUN_DIR/backtest/`。

```bash
set -e
CUDA_VISIBLE_DEVICES=0 python replay.py 0 500 & first=$!
CUDA_VISIBLE_DEVICES=1 python replay.py 500 1000 & second=$!
wait "$first"
wait "$second"
python audit.py
```

发布核验使用独立目录重新拟合权重，文件 SHA-256 与原实验一致。2,000 户短轨迹测试的全部汇总指标逐项复现。另选 28 户连续两个交易日，用流式推理接口核对原始回放，4,368 个决策点的整码全部一致，29 次成交均吻合，其中 3 次来自新增通道。该范围内逐步净值差为零。[短轨迹测试指标](results/test_short.json)
