# PANDA · Portfolio Autoregressive Next Decision Architecture

当前 SFT 模型为 **ConditionalPolicy**。每五分钟输入可见行情、当前账户和近期已执行的组合历史，生成 HOLD 或一个完整目标组合。模型的分层权重、冻结码本、路由参数和加载代码位于 [conditional_policy](conditional_policy/)；[清单](conditional_policy/manifest.json) 记录每个发布文件的 SHA-256。

## 验证模型

使用 Python 3.10。文件校验仅依赖 Python 标准库；复测输出需要 Linux、CUDA 版 PyTorch 2.5.1、NumPy 2.2.5 和 SciPy 1.15.3。在仓库根目录执行：

```bash
python conditional_policy/verify.py --files-only
python conditional_policy/verify.py
```

第二条命令对 4 条各 14 步的固定输入逐位置比较动作和整码的联合哈希。输入使用已编码的行情特征。真实账户与原始行情需要另外准备。

## 当前 SFT 的独立测试结果

| 指标 | 结果 |
|---|---:|
| HOLD / TRADE 动作准确率 | 79.34% |
| 专家调仓召回率 | 54.26% |
| 已触发的专家调仓中，成分数预测正确率 | 45.10% |
| 全部专家调仓点的严格整码命中率 | 3.22% |

[测试明细](results/conditional_sft.json) · [Tokenizer](tokenizer/) · [数据准备](docs/data.md) · [模型与训练](docs/training.md)
