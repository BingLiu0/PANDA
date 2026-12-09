# 频率约束多资产 SFT + 放宽提案择时 PPO

本目录对应 2026-12-08 多资产频率约束 SFT 的扩展提案实验 `learned` 组。冻结的 ConditionalPolicy 给出参考组合，频率约束 SFT 生成候选组合码。原提案概率阈值为 0.84354024，向下移动 1 个 logit 后约为 0.66481。择时 PPO 读取 33 维决策前特征，决定采纳或等待。相同的已成交目标会去重，年度调仓额度通过策略输入与奖励生效。千户回测允许超额成交。

## 快速运行

使用完整仓库。底层策略与码本复用同级的 [conditional_policy](../conditional_policy/)，两个新增的模型权重已随 Git 提交。环境为 Linux、Python 3.10、CUDA 版 PyTorch 2.5.1。先安装与显卡驱动适配的 PyTorch，再运行以下命令。

```bash
cd frequency_timing_ppo
python -m pip install -r requirements.txt
python prepare_kronos.py
python prepare_kronos.py --check
python example.py
```

行情前端使用官方冻结的 Kronos-base 和 Kronos-Tokenizer-base。下载脚本按固定版本获取权重并检查 SHA-256。已有同版文件时，可把两个 `model.safetensors` 分别放入对应的 `pretrained/<名称>/` 目录。使用已经对齐的 59 维行情特征可直接加载 `PortfolioPolicy`，无需加载行情前端。[上游版本及校验值](pretrained/) · [行情实现与 MIT 许可证](kronos_runtime/)

## 给自己的环境接入模型

1. 每户固定 10 只股票的顺序。持仓为这 10 只股票加最后一项现金，共 11 个非负权重，合计为 1。按账户批次初始化一次 `PortfolioPolicy(batch_size=N)`，保持行顺序，跨日复用。策略保留最近 64 步成交反馈。
2. 行情输入采用已结束的 32 根美股常规时段五分钟 K 线。向 `MarketEncoder.encode` 传入 `[N,10,32,6]` 的开、高、低、收、成交量、成交额，另传窗口内每根 K 线的起始 Unix 秒和每只股票的最新可见价。交易日有 78 个时槽。09:30 和 09:35 的窗口都截止前一交易日最后一根，09:40 首次纳入当日 09:30 开始的 K 线。跨日只拼接常规时段。返回 11 维技术特征加 48 维 Kronos 特征。
3. 每步先调用 `predict`，再把模拟器或经纪商的实际成交传给 `observe_fill`。当建议未成交，也要反馈该步成交标记及执行价下的实际权重。账户的历史最大回撤、当前回撤及已用额度均使用决策时已知值。年度额度按整篮子调仓事件计数，一次卖 A 买 B 合计扣一次。盘中接入需要先建立开盘以来的状态；短交易日和非五分钟频率需要另行对齐。

```python
from panda_inference import PortfolioPolicy

policy = PortfolioPolicy(batch_size=N)
decision = policy.predict(
    market, current_weights, trading_date, annual_budget, used_budget,
    max_drawdown_limit, current_drawdown, historical_max_drawdown,
)
# trade [N]，code [N,3]，target_weights [N,11]。HOLD 返回零码和当前权重。
# 此处由调用方处理实际成交，更新持仓、已用额度和回撤。
policy.observe_fill(filled, post_weights)
```

合成行情和完整的两步调用见 [example.py](example.py)。模型依赖三层文件。

| 文件 | 作用 |
|---|---|
| [底层组合模型及 Portfolio 码本](../conditional_policy/) | 提供参考组合编码、因果历史及码本 |
| [sft.pt](sft.pt) | 频率约束 SFT 第 3 轮，生成 HOLD/TRADE 分数与目标组合 |
| [timing.pt](timing.pt) | 扩展提案择时 PPO 第 3 批，包含原择时头与新增修正层 |

权重身份见 [version.json](version.json)。训练初始化权重独立保存在 `training/`。公开结果均为汇总指标。项目使用的账户、逐笔成交和行情数据由调用方自行提供。

## 测试与回测

| 评测 | 结果 |
|---|---|
| 频率约束 SFT，自然测试 2,000 户、156,000 个五分钟点 | 专家调仓召回 43.94%，精确率 38.01%，专家调仓整码命中 2.90% |
| PPO 短轨迹测试，2,000 户，每户 1、2 或 5 日 | 户均扣费收益率 −0.058%，同账户 HOLD +0.063%；户均最大回撤 2.026% |
| PPO 连续回测，1,000 户、209 个交易日 | 户均扣费收益率 −0.827%，同期 SFT −2.149%、HOLD −0.951%、模拟用户 −1.312% |
| 个人限制与长区间回撤 | 户均最大回撤 16.829%；671 户超过个人回撤上限，79 户超过年度调仓额度 |

该组未通过 124 户短窗口验证的预设晋级条件。其 209 日结果来自另行指定的连续回测。对照模型、综合效用、费用与逐户胜负统计见 [回测分析](results/backtest.md)。[SFT 测试](results/sft_test.json) · [PPO 选择及验证](results/selection.json) · [PPO 测试](results/ppo_test.json) · [回测汇总](results/backtest.json) · [训练与数据准备](training/README.md)

## 发布校验

在独立的仓库目录和 CUDA 环境中复测了 12 个账户的连续两个交易日。1,872 个决策点的 HOLD/TRADE 与三个整数的组合码均与原回放一致，包含 124 次 TRADE；逐项解码权重在绝对误差 1e−8 内一致。抽查 20 个股票窗口，11 维技术特征完全相同，48 维行情投影的最大绝对误差为 0.0000252。用归档的三批采样结果分别重放 PPO 更新，各批参数相对原训练结果的最大差值为 0。频率约束 SFT 的独立测试在全部 156,000 个决策点复算，结果与发布的测试指标一致。
