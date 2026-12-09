# BenchMine

用你自己的真实工作出题，在本机测哪个模型最适合你。结合 **公开基准**（基本功）和 **私人工作真实题目**（业务实战），每接入一个新模型，只需往配置里加几行、跑一条命令，就能和已有模型并排对比成绩。

---

## 一、快速安装（给新手看）

### 1. 前置条件
- **Python 3.12** 与 **`uv`**（包管理器）
- **`pi` CLI**（用于跑「改代码」类多文件修改任务，通过 `npm i -g @mariozechner/pi-coding-agent` 或本机已安装的 `pi`）
- **被测模型服务**：任意 OpenAI 兼容接口（如本地 Ollama、LM Studio、vLLM、oMLX 或云端 API / 本地路由网关）

### 2. 创建虚拟环境并安装依赖
在仓库根目录执行：

```bash
uv venv --python 3.12
uv pip install -e ".[dev]"
```

> **提示**：开源依赖里的 `openbench 0.5.3` 会依赖 `mcp<2`（2.x 移除了 `fastmcp` 旧路径），`pyproject.toml` 已自动锁定 `"mcp<2"`；另外运行时引擎会自动设置 `TAU2_DATA_DIR` 防止 `openbench` 导入期卡在拉取 `tau2-bench`。

### 3. 配置 API Key（如用到云端/网关模型）
在仓库根目录（或 `private/` 下）新建 `.env` 文件（**已加入 `.gitignore`，绝不会被提交**）：

```bash
OPENAI_API_KEY=你的密钥
# 如用 DeepSeek / Anthropic 等其他服务，按 models.yaml 中 api_key_env 填写对应变量名
```

本地免鉴权的推理服务（如 Ollama、LM Studio、vLLM、oMLX）不需要配置密钥。

### 4. 一键运行测评
```bash
# 第一步（可选，首次跑主观题时也会自动跑）：用 3 道人工标定样题校准第三方评委
./benchmine calibrate-judge

# 第二步：一条命令跑完某个模型的「公开层 + 个人层」全部测评
# （安装可编辑包后也可直接使用 `.venv/bin/benchmine`，原 `./eval` 入口继续兼容保留）
./benchmine run local-demo
```

跑完后会在 `runs/` 目录生成两份文件：
- `runs/<日期>-<模型>.json`：完整逐题记录、耗时、出错数与分数
- `runs/<日期>-<模型>.md`：可读成绩单 + 与历史所有已跑模型的**并排对比表**

如果想对比同一模型重跑两次的分数波动（检验是否在 10 个百分点以内）：

```bash
./benchmine run local-demo --tag r2
./benchmine compare runs/2026-12-09-local-demo.json runs/2026-12-09-local-demo-r2.json
```

只跑某几类题（调试或快速抽测用）：

```bash
./benchmine run local-demo --only ifeval coding music
./benchmine run local-demo --public-only
./benchmine run local-demo --personal-only
```

---

## 二、怎么加新模型？（适配本地工具与云端 API）

引擎完全不绑定任何特定推理后端，所有模型统一通过标准 **OpenAI 兼容接口**（`/v1/chat/completions`）接入。只需编辑 [`configs/models.yaml`](configs/models.yaml)（或放在未入库的 `private/models.yaml` 中覆盖），在 `models:` 下追加一段即可，无需改动任何代码：

```yaml
models:
  my_new_model:
    display_name: "新模型名称"
    vendor: "openai"                   # 用于校验：第三方评委不能和被测模型同厂家
    base_url: "http://127.0.0.1:11434/v1"
    model: "qwen3:32b"
    api_key_env: ""                    # 本地免鉴权留空 ""；云端填环境变量名如 OPENAI_API_KEY
    extra_body: {}                     # 可选：透传给特定推理引擎的额外参数（无需则留空或省略）
    context_window: 131072
    max_tokens: 16384
    pi_model: "qwen3:32b"              # 可选：pi 改代码执行器使用的模型名
    pi_reasoning: false
    pi_thinking: ""
```

### 常见本地工具与云端 API 接法

| 后端类型 | 默认 `base_url` | `api_key_env` | 可选 `extra_body` 示例 |
| --- | --- | --- | --- |
| **Ollama** | `http://127.0.0.1:11434/v1` | `""` | 通常留空 `{}` |
| **LM Studio** | `http://127.0.0.1:1234/v1` | `""` | 通常留空 `{}` |
| **vLLM / SGLang** | `http://127.0.0.1:8000/v1` | `""` 或自定义 | 按需填写引擎支持的扩展参数，或留空 `{}` |
| **oMLX** | `http://127.0.0.1:8000/v1` | `""` | 可选填写推理开关等扩展参数，或留空 `{}` |
| **云端 API（DeepSeek / OpenRouter / 网关）** | `https://api.deepseek.com/v1` 等 | `"DEEPSEEK_API_KEY"` 等 | 如 `{"reasoning_effort": "high"}` |

> **说明**：`extra_body` 是纯可选的透明透传字典——如果某个后端不支持某些推理参数（例如不需要思考开关），直接设为 `{}` 或删掉该字段即可；若本机同时维护私人模型列表，建议写在 `private/models.yaml`（已 `.gitignore`），这样公开仓库的 `configs/models.yaml` 可以保持干净。

保存后直接运行 `./benchmine run my_new_model` 即可自动进入并排对比表。

---

## 三、怎么加个人题？

个人题全部放在 `private/` 目录（**已 `.gitignore`，不会进入开源仓库**），按题型分五个子目录：

### 1. 改代码题（`private/coding/<任务名>/`）
采用 **Harbor**（`harbor-framework/harbor`）风格目录结构，执行器默认使用 **`pi`**（通过临时 `--agent-dir` 完全隔离用户全局 `~/.pi` 配置，也支持任何兼容模型）：

```text
private/coding/my_bugfix/
├── task.toml        # repo_path、base_commit（改动前提交）、test_cmd、runtime_clones
├── instruction.md   # 把 PR 需求写成题面（不泄露实现与测试）
└── tests/           # 原 PR 的验收测试文件（模型改完代码后才覆盖注入，防止偷看作弊）
```

> **为什么选 `pi` 做改代码执行器**：`pi` 原生支持非交互 `-p --no-session` 模式、自带读写/编辑/命令行工具且可直接经 `models.json` 接入任意本地推理服务或云端 OpenAI 兼容网关；同时我们在每次运行时生成临时 `--agent-dir` 和 `git clone --shared` + APFS 写时克隆（`cp -Rc`）的隔离副本，模型怎么改都不会污染原仓库或本机 `~/.pi`。

### 2. 写曲谱题（`private/music/<任务名>/`）
```text
private/music/my_song_task/
├── task.yaml        # expected_tempo、required_tracks、required_sections、音阶/时值规则
├── instruction.md   # 编曲或修复需求
└── base.song.yaml   # 可选：待修改的原曲谱
```
如果 `vibeband` 不在系统 `PATH` 里，可在未入库的 `private/local.yaml` 里写一行覆盖路径：
```yaml
personal:
  vibeband_bin: "/path/to/vibeband"
```

### 3. 指令遵循题（`private/instruction_following/tasks.yaml`）
按 YAML 列表追加 `id`、`prompt` 和 `checks`（支持 `json_object` 严格字段/类型/枚举、`sentence_count`、`char_count`、`word_count`、`exact_lines`、`must_contain`、`must_not_contain`、`markdown_table`、`regex_match`），全部由 Python 程序确定性判分。

### 4. 中文汇报/总结（`private/zh_report/tasks.yaml`）与中英互译（`private/translation/tasks.yaml`）
每题写清楚 `prompt`、`key_points`（答案要点列表）与 `pass_rules`（硬性通过规则）。打分采用与被测模型**不同厂家**的独立评委（在 `configs/models.yaml` 的 `judge:` 配置），并参考 `zenzen-sol/personal-benchmark` 先在 `private/judge_calibration.yaml` 上与人工 3 题标定全部一致后才启用。

---

## 四、目录结构与公开层说明

- **公开层引擎**：基于 `groq/openbench`（底层为 `inspect-ai`），涵盖 5 类未饱和基准（已排除饱和的 HumanEval 与 GSM8K），抽样规模控制在单模型 1 小时内跑完：
  1. **GPQA Diamond**（高难学科推理）
  2. **LiveCodeBench**（取最新月份竞赛题，子进程实测）
  3. **IFEval**（格式与约束指令遵循）
  4. **GraphWalks**（长上下文多跳图推理）
  5. **C-Eval**（中文综合知识）
- **个人层**：客观题默认每题跑 **2 次**（`objective_repeats: 2`），取平均通过率；主观题经第三方评委对表后按要点和通过规则判分（默认 `subjective_repeats: 2`）。
- **分数解读原则**：由于为控制单轮 1 小时耗时而做了小样本抽样（每类 5–16 题），单次运行存在 1 题级别的随机/评委边界波动属正常现象，**每项题少、单次有波动、应看多轮平均**；同时「改代码」类的 240s 超时或外部网关 `429` 限流属于基础设施异常，解读模型编码能力时应与真实单测失败分开统计。

---

## 五、第二版规划：自动挖本机会话出题（设计思路）

第一版先手动精选题库以保证判分基准绝对可靠；第二版计划增加「自动挖掘本机历史对话（如 Claude Code / pi / Orca 会话日志）」管线：
1. **日志采集与脱敏**：扫描本地会话文件，剥离路径、密钥、人名与隐私项目名，只保留任务意图、上下文摘要与最终验收状态。
2. **候选筛选与去重**：优先抽取「曾反复修改超过 2 轮才做对」「用户明确纠偏过」「或自带命令行测试/检查器验证」的真实对话片段。
3. **自动成题与入库**：由高阶模型把筛选出的会话改写成标准的 `instruction.md` / `tasks.yaml`（含自动提取的要点与程序校验规则），经人工抽检确认后进入 `private/` 题库，形成「日常干活越久、测评题库越贴合自己」的闭环。
