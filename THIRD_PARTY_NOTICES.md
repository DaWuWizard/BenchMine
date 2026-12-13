# 第三方声明

BenchMine 自有代码与示例按 [MIT](LICENSE) 发布。下列源码片段保留上游授权。

| 随 BenchMine 分发的内容 | 来源 | 授权 |
| --- | --- | --- |
| `public_banks.py` 中的 WritingBench 评委提示词，已调整格式及模板插值 | [X-PLUG/WritingBench `prompt.py`](https://github.com/X-PLUG/WritingBench/blob/ae2d5176449b7b769815482641d35926f26793eb/prompt.py) | [Apache-2.0](LICENSES/WritingBench-Apache-2.0.txt) |
| `public_banks.py` 中的 IFEvalCode 约束检查前导导入列表，BenchMine 改为通过本机沙盒文件执行检查脚本 | [inspect_evals 的 IFEvalCode `utils.py`](https://github.com/UKGovernmentBEIS/inspect_evals/blob/a68dade7efb803ef50c8442d3f16264b293d1414/src/inspect_evals/ifevalcode/utils.py) | [MIT](LICENSES/inspect_evals-MIT.txt)，Copyright (c) 2024 UK AI Security Institute |

`openbench`（[MIT](https://github.com/groq/openbench/blob/main/LICENSE)）等依赖由包管理器单独安装，授权声明随各依赖提供。运行时下载的公开题库及评测输出适用各上游条款，见 [README 的公开题库说明](README.md#四目录结构与公开层说明)。其中 Ai2 的 [IFBench 授权说明](https://github.com/allenai/IFBench#licensing) 列明代码为 Apache-2.0、数据为 ODC-BY-1.0，并提示生成数据可能还受第三方模型条款约束。
