# BenchMine

用你自己的真实工作出题，在本机测哪个模型最适合你。结合 **公开基准**（基本功）和 **私人工作真实题目**（业务实战），每接入一个新模型，只需往配置里加几行、跑一条命令，就能和已有模型并排对比成绩。

---

## 一、快速安装（给新手看）

### 1. 克隆与安装

安装 [uv](https://docs.astral.sh/uv/getting-started/installation/)，然后在终端运行以下命令。`uv venv` 会选用 Python 3.12，本机缺少该版本时 uv 默认会下载。公开指令遵循试跑只需要这些 Python 依赖和一个运行中的 OpenAI 兼容模型服务。

```bash
git clone https://github.com/DaWuWizard/BenchMine.git
cd BenchMine
uv venv --python 3.12
uv pip install -e ".[dev]"
```

### 2. 填写自己的模型别名

打开 `configs/models.yaml`，使用预置的 `models.local-demo`。如果你已在 Ollama 启动了 `qwen3:32b`，可以直接试跑。如果你用的是 LM Studio、vLLM 或其他本机服务，只需把 `base_url` 和 `model` 改成已启动服务的 API 基址和模型 ID。基址通常以 `/v1` 结尾，BenchMine 会向该基址发送 `/chat/completions` 请求。以下是示例中的必要字段。

```yaml
models:
  local-demo:
    vendor: "local"
    base_url: "http://127.0.0.1:11434/v1"
    model: "qwen3:32b"
    api_key_env: ""
    max_tokens: 8192
```

本机服务免鉴权时，将 `api_key_env` 保持为空，无需创建 `.env`。只有接口要求认证时，才把 `api_key_env` 改成变量名，例如 `BENCHMINE_MODEL_API_KEY`，再用环境变量或仓库根目录已 gitignore 的 `.env` 提供实际密钥。远程接口请用服务商提供的 HTTPS 地址。可以把 `local-demo` 改成自己的别名，后续命令也要使用该别名。保留文件中顶层的 `judge:` 模板即可。

### 3. 先跑三道公开 IFBench

```bash
./benchmine compare local-demo --tier quick --only ifbench --max-tasks 3 --yes --tag first-run
./benchmine report local-demo --tag first-run
```

首次从 Hugging Face 取得 [Ai2 IFBench 测试集](https://huggingface.co/datasets/allenai/IFBench_test)，并为本地规则判分准备 NLTK 数据。`--only ifbench` 仅向上述模型服务发公开题面。选择本机服务就无需付费 API，此套件也无需评委。确认终端显示已判分的样本，环境错误栏会列出模型连接、题库下载和工具故障。

无法访问公开题库时，可替换为仓库自带的合成指令遵循题。以下的 `cp -n` 会保留已有任务文件，请在干净克隆中试跑示例。

```bash
mkdir -p private/instruction_following
cp -n examples/instruction_following/tasks.yaml private/instruction_following/tasks.yaml
./benchmine compare local-demo --tier quick --only instruction_following --max-tasks 1 --yes --tag first-run
./benchmine report local-demo --tag first-run
```

JSON 与 Markdown 成绩单写在 `runs/`，原始公开层 Inspect 日志写在 `runs/inspect_logs/<模型别名>/`，历史库是 `runs/history.sqlite`，`report` 会打印生成的 `runs/report-*.html` 路径。

### 4. 按任务启用可选能力

- `pi` CLI 供私人多文件改代码题使用，可以用 `npm i -g @mariozechner/pi-coding-agent` 安装。BenchMine 从自己的 `models.yaml` 读取端点和模型配置，目前不会读取已有 pi 模型目录。私人改代码使用隔离的 pi 执行器，需要 macOS `sandbox-exec`，探测失败时该题记环境错误。VibeBand 只供曲谱题使用。IFBench 和示例指令遵循题只需模型接口。
- WritingBench 中文写作、私人中文汇报和翻译需要评委。将 `configs/models.yaml` 的 `judge:` 中的 `vendor`、`base_url`、`model` 和 `api_key_env` 换成自己的独立 OpenAI 兼容评委。私人主观题另需 `./benchmine calibrate-judge`。评委会收到判分所需的题面、回答与评分标准，请按任务授权选择端点。
- `add --from-repo`、`add --from-chat` 和 `add --from-session` 用本机 `127.0.0.1` 模型挖题并试做。从会话挖题时先脱敏，再交给本机模型，产出草稿仍需人工复核。后续 `compare`、`run` 或 `quick` 正式评测会把选中的题面及任务所需上下文发给配置的被测模型。`private/` 只控制本地存放和 Git 忽略。涉及私有材料时，请使用合规端点，并确认允许哪些模型与评委接收哪些材料。
- 公共题库的授权各自独立。扩跑其他套件前，请核对[下方的公开题库授权](#四目录结构与公开层说明)，包括 C-Eval Hard 的非商业条款和 IFBench 的数据署名及来源条件。上游源码声明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

### 5. 日常命令

第二版的日常用法主要如下（设计见 [`docs/v2-design.md`](docs/v2-design.md)）：

```bash
# 第一次：回答一次「主要拿模型干什么、能花多少时间和额度」，存进 configs/profile.yaml
./benchmine setup

# 之后：一句话比几个模型，自动按用途挑类目；--tier quick 快筛淘汰、默认对比、--deep 决胜（见下方题量表）
./benchmine compare qwen4 hy41flash
./benchmine compare qwen4 hy41flash --deep    # 只跑对比档前三，题量翻倍、重复 3 次
./benchmine compare qwen4 hy41flash --tier quick  # 约 20 分钟快筛，只淘汰掉队的

# 回看历次成绩（本地 SQLite 历史库 runs/history.sqlite）
./benchmine history qwen4 --trend

# 网页报告：每个模型、每条渠道一条趋势线（单个 HTML 文件，不联网）
./benchmine report
./benchmine report qwen4 hy41flash --open

# 额度紧的时候：省额度三件套
./benchmine compare qwen4 hy41flash --adaptive          # 个人题只挑历史上有区分度的那几道
./benchmine compare qwen4 hy41flash --budget-min 20     # 预算模式：20 分钟内挑最有用的题量
./benchmine compare qwen4 hy41flash --early-stop        # 提前停：分数区间一分开就少测后面的

# 长时间跑：脱离会话后台执行，日志末尾自动写 EXIT=… 和耗时
./benchmine launch compare qwen4 hy41flash --log runs/compare.log
```

> **后台启动与并发**：`launch` 是统一的评测进程入口（新会话启动，终端断开也不影响；
> 无论正常结束、报错还是被信号打断，日志末行都是 `EXIT=<码> ELAPSED_SEC=<秒> FINISHED_AT=<时间>`）。
> 调度默认保守：同一模型 1 个类目同时跑；没有显式配置时仍是老老实实的串行。
> 在 `configs/models.yaml` 里给模型或渠道写 `category_parallelism` 决定几类并行；
> `max_connections` 是可选的渠道硬上限，写了才限流并均摊到各类目，没写就不额外限制并行；
> `quota_pool` 相同的模型一定排队（多个 MiniMax 共套餐就写同一个池名），不同池可以同时跑。
> 整类撞限流时按 2s → 4s → 8s 指数等待并自动重跑，等待秒数记在结果和日志里；
> 计分规则不变，等待本身不算分，部分题已经测到时不会重跑整类。

已登录的 Harness 可用 `./benchmine harness list` 查看支持状态，用 `./benchmine harness smoke pi` 试答一道合成题。模型选择、公开文本对比和版本支持见 [Harness 使用说明](docs/harnesses.md)。

出题与换题（第三期）：

```bash
# 把一件真实工作变成一道题：口述、或从本机 PR / 对话记录里挖
./benchmine add --type zh_report --describe "把一次线上故障写成给上级的复盘"
./benchmine add --type coding --from-repo ~/work/myrepo --pr 1234
./benchmine add --type instruction_following --from-chat ~/Downloads/chat.jsonl
```

- **add 只写 `private/`**（不入库的私人题库）：`--dest` 指到仓库里的目录会被直接拒绝，
  因为写进去就会被 commit 推上去。想开源某道题：先写进 `private/`，看过内容后再自己手动挑到
  `examples/`（仓库里已放好写法示范）。
- **从 PR 和对话记录挖题时只能用本机模型**：引擎会检查模型地址是不是 `127.0.0.1`，
  是云端就直接拒绝，素材一步不发出去。出题模型和试做模型都要过这一关
  （试做也会把题目原文发过去），急着跳过试做可以加 `--no-trial`。
- 草稿会先让参考模型试做一遍并把结果打印出来，你写 `yes` 才落盘（`-y` 跳过提问）。
- 改代码题的草稿要自己补**两项**才能跑：`task.toml` 里的 `repo_path`（本机仓库结对路径，
  同时把 `base_commit` 填成改动前的提交号）和 `test_cmd`（验收测试命令）。
  没填完的题测评时会直接跳过并提醒差哪两项，**不会拿半成品算 0 分**。

#### 自动发现本机会话来挖题（第一版：Claude Code / Codex / pi / OpenClaw）

不用再手动翻 JSONL。先只列 metadata，选定一条会话后才读正文；正文先脱敏，
再交给 **本机模型**（127.0.0.1）改写成每题 8000–12000 字的草稿。

```bash
# 1) 只列可挖会话：轮数、时长、工具调用、改文件/提交数；不显示任何对话内容
./benchmine sessions list --source claude pi --limit 30
./benchmine sessions doctor --source claude codex pi openclaw

# 2) 选定一条会话（支持完整 ID / 可区分前缀 / source:id）
./benchmine add --from-session <session-id> --source claude --candidate-limit 12

# 只想看候选题列表、暂时不落草稿
./benchmine add --from-session <session-id> --list-only

# 兼容写法：add 里也能直接列；等价于 sessions list
./benchmine add --list-sessions --source pi
```

- 根目录靠环境变量发现：`CLAUDE_CONFIG_DIR`、`CODEX_HOME`、
  `PI_CODING_AGENT_SESSION_DIR` / `PI_CODING_AGENT_DIR`、`OPENCLAW_STATE_DIR` /
  `OPENCLAW_HOME` / `OPENCLAW_PROFILE`。没装或目录不存在就跳过，不报错。
- Codex 的 `.jsonl.zst` 需要 `zstandard` Python 包或系统 `zstd` 命令；
  缺了解码器会在 `doctor` 里标 `needs-zstd`，不会假装能读。
- 读取有硬上限：压缩文件大小、解压后总字节、单行长度任一超限就标 `too-large` 并跳过；
  普通 JSONL 和 zstd 命令回退都走同一套流式计数，不会把整份会话读进内存。
- 遇到没见过的 `version` / `cli_version` 主版本标 `schema-unknown`，
  完全没有版本字段标 `version-missing`；两者都停手，不猜字段、不静默解析。
- 指向扫描根目录之外的符号链接一律跳过；`--limit N` 按源文件修改时间取最新 N 条。
- 元数据粗筛只流式数结构键、不驻留正文，统计只是用于排序的近似指标；
  `add --from-session` 按 ID 直接定位，优先看文件名，必要时只读候选会话头部最多 200 个事件，
  不会先扫全部会话再匹配。
- 三层漏斗：元数据粗筛 → 本地规则按用户指令切段并看可验证性/自包含/大小 →
  仅本机模型给前 10–20 段打分改写。模型产出的题面在落盘前也会再脱敏一次。
  候选题只列元信息，长题面写在 `private/session-import/<时间>-<来源>-<会话>/`，
  目录权限 0700、文件权限 0600，必须人工复核后再考虑入库。
- `assert_source_allowed()` 沿用原有隐私闸门：云端模型地址会在读正文之前被拒绝；
  列表、体检、报告都不含正文，也不上传。
- 本版**不做** T3 Code / Orca（SQLite）、Antigravity、WorkBuddy；它们只在后续清单里，
  当前适配器遇到这些目录会直接跳过。

```bash
# 每季度换题：拉新题 -> 两个模型试做只留有区分度的 -> 去重 -> 打题库版本号
./benchmine refresh                  # 先演练，不写文件
./benchmine refresh --apply          # 确认后再写，同时升版本号
./benchmine refresh --stamp          # 只打一个版本号
```

换题的两条规矩：全对或全错的题一律扔掉（分不出模型好坏）；
授权不让转发的题只生成下载脚本放在 `private/refresh/scripts/`，题目本身不入库。
新题先进 `private/refresh/incoming/` 当草稿，人过目后再挑进正式题库。
每次运行（`compare` / `run` / `quick`）都会在成绩单和历史库里记下用的是哪一版题
和一份**题库指纹**：指纹按题目内容算（题号 + 题面 + 判分要点），只改题干也算换题，
所以换题前后不会混在一条趋势线上比。

维护用命令（不常用）：

```bash
# 日常体检：约 3 分钟的锚点题 + 一道画图题 + 延迟/输出长度，判断模型有没有「降智」
./benchmine quick qwen4                 # 和基线比，给 正常 / 可疑 / 降质
./benchmine quick qwen4 --baseline      # 新模型头一次：连跑 3 次量出正常波动范围
./benchmine quick qwen4 --channel magpie/auto   # 同一模型换 Magpie 渠道，成绩分开记
./benchmine quick qwen4 --only A01 A02 A03      # 只跑几道锚点题（小样本试跑）
```

`--only` 跑的是几道题的子集，所以基线按「题集」分开存：子集只跟同一套题的基线比，
找不到就老实说「还没有基线」，不会拿全量 20 道的基线去判子集降质。
基线三次成绩碰巧一样（标准差为 0）时，波动按「一题」当下限，掉一道题不会直接判降质。

锚点题放在 `private/anchors/tasks.yaml`（不入库）：题目与参数（温度 0、最长输出）全部锁死，
改一个字就算换题、旧基线自动作废。没有这份文件时 quick 会直接提示你去建。

```bash
./benchmine run qwen4                # 全量档：所有类目全部题目
./benchmine run qwen4 --public-only  # 只跑公开层
./benchmine diff A.json B.json       # 同一模型两次重跑的分数差，看稳不稳
./benchmine merge runs/a.json runs/b.json   # 合并分批跑出的结果
./benchmine calibrate-judge          # 校准第三方评委（跑主观题前）
```

常用开关：`--only 类目…` 只跑指定类目、`--max-tasks N` 每类最多几道题（小样本试跑）、
`--category-timeout-min N` 单类最多跑几分钟（超时归为环境错误并接着跑）、`-y` 不提问。

跑完后会在 `runs/` 目录生成：
- `runs/<日期>-<模型>[-tag].json`：完整逐题记录、耗时、出错数与分数
- `runs/<日期>-<模型>[-tag].md`：可读成绩单 + 与历史所有已跑模型的**并排对比表**
- `runs/history.sqlite`：本地历史库，`history` 命令和后面的网页报告都从这里读

> **环境错误不计分**：429 限流、连不上、服务端 5xx、缺依赖/工具故障、请求回来但空无一字
> 都属于「没测到」，会单独列出来、不算进分数、**也不进分母**；用 `./benchmine history --env-errors`
> 可以看哪些题因为环境问题没测到、需要重跑。
>
> **超时补跑，仍超时才记 0**：单题最多跑 **900 秒**（`configs/benchmarks.yaml` 的
> `public.request_timeout_sec` / `sample_time_limit_sec`）。撞了时限的题会用放宽的时限
> （`public.timeout_retry_sec`，默认 900 秒的两倍）**自动补跑一次**：补跑完成就按补跑结果计分；
> 补跑仍超时算「没做出来」，**进分母记 0 分**，报告里单列这些题和超时原因（每次请求的耗时、
> 重试次数与原因、已收到的输出量；inspect-ai 0.3.125 不支持流式，挂死那次请求收不到半截输出，
> 如实留空）。
>
> **被截断的回答单列**（公开层）：撞输出上限没写完（`stop_reason=max_tokens` / `model_length`）的回答
> 不记答错、不进分母，成绩单里单独列出；碰巧答对的截断回答也一样不计。
>
> **有效题太少就标「无结论」**：一个类目至少测到 `public.min_graded_samples`（默认 3）道题、
> 且至少占抽题数的 `public.min_graded_ratio`（默认 50%），否则成绩单写「无结论」，
> 不拿 3 道题的高低去比模型。题数按题号去重（一道题重复跑 3 次还是 1 道题），
> 分数也是一道题一票（先题内平均再跨题平均，与个人层同口径）。
>
> **跨模型只比同一套题**：并排对比不只看题数，还看各自没测成的题号是不是一样；
> A 超时掉了 q1/q2、B 超时掉了 q7/q8 时，两边比的不是同一批题，
> 这种行不判定「该用谁」、也不进「总分只算共有类目」。
>
> **本机模型不走代理**：环境里如果设了 `http_proxy`（如 Clash），BenchMine 会自动把
> `127.0.0.1`、`localhost` 加进 `no_proxy`，避免本地推理请求被塞进代理卡住（见 `src/benchmine/net.py`）。

如果想对比同一模型重跑两次的分数波动（检验是否在 10 个百分点以内）：

```bash
./benchmine run local-demo --tag r2
./benchmine diff runs/2026-12-09-local-demo.json runs/2026-12-09-local-demo-r2.json
```

只跑某几类题（调试或快速抽测用）：

```bash
./benchmine compare local-demo --only ifeval coding music --max-tasks 3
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
    # 可选调度参数（默认都是 1，即保守串行）
    max_connections: 2                 # 同一渠道最多几条并发请求
    category_parallelism: 2            # 同一模型最多几个类目同时跑
    quota_pool: "my-account"           # 同池模型排队，不同池并行
    channels:                          # 旧写法 channels: {magpie/auto: auto/Qwen4} 仍可用
      magpie/auto:
        model: auto/Qwen4
        max_connections: 2
        category_parallelism: 2
        quota_pool: magpie-account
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

保存后直接运行 `./benchmine compare my_new_model 另一个模型` 即可进入并排对比表。

---

## 三、怎么加个人题？

个人题全部放在 `private/` 目录（**已 `.gitignore`，不会进入开源仓库**），按题型分五个子目录。

> 不想手写也可以直接用 `./benchmine add`：口述一件事，或让它从本机 PR、对话记录里挖，
> 引擎自动写出题面、评分规则和检查程序，并让参考模型试做一遍给你看（写法示范在 `examples/`）。

### 1. 改代码题（`private/coding/<任务名>/`）
采用 **Harbor**（`harbor-framework/harbor`）风格目录结构，执行器默认使用 **`pi`**（通过临时 `--agent-dir` 完全隔离用户全局 `~/.pi` 配置，也支持任何兼容模型）：

```text
private/coding/my_bugfix/
├── task.toml        # repo_path、base_commit（改动前提交）、test_cmd、runtime_clones、expected_test_count
├── instruction.md   # 把 PR 需求写成题面（不泄露实现与测试）
└── tests/           # 原 PR 的验收测试文件（模型改完代码后才覆盖注入，防止偷看作弊）
```

> **为什么选 `pi` 做改代码执行器**：`pi` 原生支持非交互 `-p --no-session` 模式、自带读写/编辑/命令行工具且可直接经 `models.json` 接入任意本地推理服务或云端 OpenAI 兼容网关；同时我们在每次运行时生成临时 `--agent-dir` 和 只含 `base_commit` 一个提交的浅拉取 + APFS 写时克隆（`cp -Rc`）的隔离副本，模型怎么改都不会污染原仓库或本机 `~/.pi`。
>
> **模型和验收测试都在沙盒里跑**（见下一节）：副本只是「不弄脏原仓库」，真正拦住越界读写的
> 是 macOS 自带的 `sandbox-exec`。
>
> `expected_test_count` 填正确解应当通过的测试项数，`skip` / `xfail` 不计入。
> 旧题省略这个字段时，先在独立沙盒用原始提交运行隐藏测试。只有收集与报告数量一致、无跳过或
> 收集及夹具错误，才能用这次的测试总数作为预期。原始提交的断言失败允许用于确认数量。
> 遇到基线无法导入、预期跳过或其他无法确认的情形，结果记 `task_config` 并排除该次评分。
> 所有代码题通过 `test_files` 声明可信测试和辅助文件。显式预期的 pytest 题也会在模型运行前
> 验证解释器和测试选择。旧结果中标为未计分的类目会从历史趋势和 `diff` 中排除。
>
> 隐藏测试在收集时直接导入待新增的项目符号时，在题目中同时声明 `expected_test_count` 和
> `expected_new_symbols = [{ module = "widget", symbol = "render", path = "src/widget.py" }]`。
> `path` 指向可信起始提交中已有的项目模块。缺失的测试依赖和其他未获确认的收集错误记 `task_config`。

#### 沙盒（PR #2）：模型能执行命令，所以必须关起来

改代码题会把云端模型的回复交给本机 `pi` 去执行——它当然会老实改代码，但也可以顺手翻一翻
`~/Desktop`、读 `private/` 里的参考答案和隐藏测试、把 `~/.ssh` 和钥匙串里的东西发到外网。
所以每道题的 `pi` 进程和验收测试都套在 macOS 自带的 `sandbox-exec`（Seatbelt / SBPL）里，
**不引入 Docker、不需要管理员权限**。策略写在 `src/benchmine/sandbox.py`，读、写、网络都从全禁出发逐条放通：

| 维度 | 放通 | 拦住 |
|---|---|---|
| 写 | 做题阶段的任务副本、验收阶段的临时产物目录、`/dev/null` 等字符设备 | 主目录、`/tmp`、别的题目的临时目录、系统目录 |
| 读 | 运行必需的软件目录（`/usr`、`/System/Library`、Homebrew 的 `Cellar` 等）、解释器与 `pi` 的安装目录、本题临时目录 | 主目录其余内容（`private/` 参考答案、隐藏测试、`~/.ssh`）、数据盘、钥匙串、`/Library` 应用数据、`/opt/homebrew/var`、别的题目的临时目录 |
| 设备 | `/dev/null`、`/dev/urandom` 等无状态设备 | 别的终端（`/dev/ttys*`，正在敲的密码截不走） |
| 进程 | 自己 fork/exec；信号与进程信息只限**同一个笼子里**的进程 | 杀掉笼子外的进程、读别的进程的环境变量 |
| 系统信息 | 按名字前缀白名单放通的 sysctl（`hw.*`、`kern.os*`、`net.*`…） | `kern.proc*`（进程表） |
| 环境变量 | 只有 `PATH`/`HOME`/`TMPDIR`/语言项，**从空白开始拼** | 终端里 `export` 的云厂商密钥、GitHub token、Orca 配对码 |
| 网络 | 只有本地模型代理那一个端口（模型调用阶段） | 其余全部：网关其它接口、别的本机端口、公网 TCP/UDP；**验收阶段完全断网** |

配套的几条硬规矩（都是复核发现过的越狱路径，改代码时别改回去）：

- **模型接口走本地代理**（`src/benchmine/model_proxy.py`）：沙盒里的 `models.json` 只有代理地址和
  占位密钥；代理只放行本题所测模型的对话请求。请求体不原样转发，而是按白名单逐层重组
  （`src/benchmine/chat_request.py`）：服务端内置工具、远程图片链接、同一字段写两遍一律拒。
  https 上游走 TLS，云端地址照旧走环境里的 HTTPS 代理。
- **只读名单只根据原仓库推算**：看模型改过的目录的话，一条软链接就能把整个根目录放通。
- **不给模型看后续提交**：副本只拉 `base_commit` 一个提交。
- **验收前依赖目录换回原版**：`runtime_clones`（如 `.venv`）从原仓库重新拷，换解释器没用。
- **验收阶段完全断网**：验收跑的是模型写的代码，`TaskSandbox.endpoints` 默认是空的。
- **沙盒外不执行模型能改的东西**：模型改完不再跑 `git diff`（`.git/config` 里的 `core.fsmonitor`
  就是一条会被执行的命令），改动量由 `_diff_stat` 对着运行前快照在 Python 里算。
- **不跟随模型留下的软链接**：隐藏测试由 `_safe_write_into` 写入，路径每一级先 `lstat`，
  遇到软链接就删掉重建成真目录，绝不顺着链接写到笼子外。
- **验收输入只读**。将候选源码复制到新目录，恢复原题 pytest 配置和测试目录，再注入每份
  `test_files`，重建声明的 `runtime_clones`。沙盒只给临时产物目录写权限，`tmp_path` 仍可用。
  基线和正式验收使用各自的目录、依赖副本和临时产物，且都断网。
- 测试与应用源码混放时按 `test_files` 保护精确路径，专用的 `tests_hidden` 目录整体从可信输入重建。
- **pytest 使用可信的启动输入**。启动器先从可信解释器的依赖目录加载 pytest，再设置应用导入路径。
  支持单行或多行 `pythonpath`、`./src`、命令前置 `PYTHONPATH=`、`python -m pytest`、
  `python pytest` 和已有的虚拟环境 `bin/pytest`。仓库内的 pytest 解释器应声明在 `runtime_clones` 中。
  裸 `pytest` 优先使用题目声明的虚拟环境。未声明虚拟环境时，使用评测器基础解释器和隔离复制的 pytest 依赖。
  `-c` / `--config-file` 使用可信起始提交中的配置文件，保留配置目录和相对路径语义。
  自动发现交给题目运行时的 pytest，在候选运行前选定单一可信配置。正式验收沿用该配置和根目录。
  正式评分只接受 `test_files` 指定的测试文件。可用 `-k`、`-m` 和节点 ID 选择要执行的用例。
- **验收按 JUnit 核对实际通过数**。退出码为零、通过数等于可信预期且无失败，才可能通过。
  正常的 `skip` / `skipif` / `xfail` 受 `max_skipped` 约束，默认上限是预期通过数的一半向下取整且至少一项。
  `subtests` 按报告的 `<testcase>` 元素计数。
- **结束时杀光后台进程**（`src/benchmine/box_processes.py`）：每次运行的策略带一个独有指纹，
  脱离进程组、清空环境变量也认得出；不会误杀别的带沙盒的应用。
- **标准输入接 `/dev/null`**：笼子里读不到你终端里敲的字。
- **沙盒起不来就记环境错误**（`kind=sandbox`）：探测函数 `probe_sandbox()` 真跑一次空笼子，
  每题再用 `TaskSandbox.validate()` 拿真策略跑一次 `/usr/bin/true` 自检；失败就作废这一题，
  **绝不退回不隔离地跑**。
- 只支持 macOS（`sandbox-exec` 是系统自带组件）；Linux 上会直接记环境错误，不会偷偷裸跑。

**拦不住的（如实说明，别当成已经解决）：**

- **同进程评分仍有残余边界**。候选源码与隐藏测试同进程运行，可以影响解释器内的报告和测试状态。
  公开 IFEvalCode 的完成口令也属于同进程检查。本轮用自编夹具覆盖只读文件边界、原题配置、导入根、
  venv 启动、多文件验收、正常跳过和缺失可信预期的结果。真实私人题未参与本轮验证。
- pytest 启动跳过 `.pth` 的隐式环境初始化。编辑安装或外部路径所需的导入根请通过可信配置明确列出，
  需要生成文件的测试请在临时目录写入。旧式非 pytest 命令沿用退出码语义，依赖题目提供可信脚本。
- 笼子里仍读得到：系统和已装软件目录、部分系统信息（sysctl 含 `net.*`）、各级父目录是否存在，
  `.git/config` 里有原仓库的路径（路径可见，内容读不到）。
- **设备/机器标识读得到**：`ioreg`（`IOPlatformSerialNumber`、平台 UUID、蓝牙配对设备名）、
  `nvram -p`、`system_profiler`、`netstat` 在笼子里都能跑（实测）。里面没有个人文件或密钥，
  但能拿到这台机器的硬件标识与已配对设备清单。
- **pi / node 的只读放通是整个 npm 全局 `node_modules`**，不是只放通 pi 自己的包：
  npm 把依赖提升到上一层，只放通 pi 的包目录它就跑不起来。因此所有全局安装的 npm 包
  （`@anthropic-ai/claude-code`、`openclaw` 之类）的源码在笼子里都可读——实测里面没有
  用户自己的密钥或配置（配置都在主目录，读不到）。
- **收尾清理是按 pid 发信号的**：先扫出「带本次指纹」的 pid，再逐个 `SIGSTOP`/`SIGKILL`。
  扫描到发信号之间若某个进程刚好退出、pid 又被无关进程复用，理论上会误伤那个进程
  （窗口在毫秒级；实测 942 个进程、两次运行并发都没有误伤）。
- 模型可以无限次调用自己（花钱不设上限）；本地代理没有鉴权，评测期间本机其它进程也能借它调这个模型。
- 上游如果配的是远程 `http://` 地址，密钥仍是明文发送（配置问题，请用 https）。
- 验收完全断网、也不许监听端口：需要起本地服务的测试会失败。
- 不限制 CPU / 内存 / 磁盘用量；`runtime_clones` 之外的依赖目录不会换回原版。
- 清理进程用的是系统私有接口 `sandbox_check`，`sandbox-exec` 也已被 Apple 标记 deprecated；
  系统升级后失效会记环境错误（开跑前自检），不会不隔离地跑。
- 换机器后先跑 `pytest tests/` 复核。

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

当前题库版本 **`2026.12.13-r7`**（指纹见 `configs/bench_version.yaml`）：IFEval 已并入 IFBench，C-Eval Hard 替换原 C-Eval，三档已移除 LiveCodeBench，题量变化纳入指纹。

- **公开层引擎**使用 `groq/openbench` 和 `inspect-ai`。当前启用 GPQA Diamond、IFBench、WritingBench 中文子集、GraphWalks 和 C-Eval Hard。计划按用途选用这五类题。IFEval 已并入 IFBench。
- **LiveCodeBench 停用**。发布版移除了模型代码执行器与远程测试数据的 pickle 解码器，所有档位跳过，`--only livecodebench` 会报错。历史报告保留原类目名称。
- **IFEvalCode 停用**。隔离复核与数据授权待确认，默认配置各档位都跳过。

### 新接入的公开题库：口径、授权与耗时

| 题库 | 考什么 | 判分 | 单模型抽题 | 数据授权 |
| --- | --- | --- | --- | --- |
| GPQA Diamond | 高难学科推理 | 选择题 | 对比 80 / 决胜 160 | CC BY 4.0，需在 [Hugging Face 数据集页](https://huggingface.co/datasets/Idavidrein/gpqa)接受访问条件后认证下载 |
| IFBench | 58 种域外可验证约束 + 真实 prompt，专治在 IFEval 老约束上过拟合（IFEval 已并入，不再单列） | 本地规则判分，严格/宽松两级 | 对比 80 / 决胜 160 | 代码 Apache-2.0；数据 ODC-BY-1.0（官方 README 写明，HF 卡片未声明 license） |
| IFEvalCode | 带约束的代码生成（命名规范、行数、禁用结构…），每题中英文两版题面 | 单测通过 **且** 约束守住才得 1 分（两指标都单独报出来） | 停用中 | **查不到**（HF 数据集卡片未声明 license，官方代码仓库无 LICENSE 文件） |
| WritingBench 中文 | 中文写作与汇报（学术、财经、政法、文艺、教育、营销六个领域） | 5 条实例级评分标准各请评委打 1~10 分，平均分 / 10 折算成 0~1 | 对比 30 / 决胜 60 | Apache-2.0（仓库 LICENSE 已核实） |
| C-Eval Hard | 官方从 C-Eval 里挑的 8 门数理化难题（高等数学、离散数学、概率统计、大学/高中理化）；来源 `hkust-nlp/ceval`，运行时取 `ceval/ceval-exam` | 选择题提取 `ANSWER: X` 判分 | 对比 8 科×4=32 / 决胜 8 科×8=64 | 代码 MIT；数据 CC BY-NC-SA 4.0（**仅非商业评测**），不转存、不转发题目本身，只按官方数据源运行时取用 |
| GraphWalks | 长上下文图推理 | 答案比对 | 对比 8 / 决胜 16 | MIT，见 [OpenAI GraphWalks 数据集](https://huggingface.co/datasets/openai/graphwalks) |

共同口径：

- **固定抽题**：按 `sha256(套件:种子:题号)` 排序取前 N 题，`sample_seed` 写在
  `configs/benchmarks.yaml` 里（改种子就算换题，题库指纹跟着变）。同一批题号给所有模型考，
  抽到的题号记在成绩单的 `sample_ids` 里，事后能核对两边比的是不是同一批题。
- **超时补跑与接口错误**：普通题时限 900 秒；GPQA / IFBench /
  C-Eval Hard 这几类难题**首轮 1800 秒**，撞时限按 `timeout_retry_sec`（默认两倍）补跑一次。
  补跑仍超时算没做出来（进分母记 0），成绩单另列**超时率**（类别与整轮都有），
  超时次数不藏进总分、也不当成「环境错误 0」；429 / 连不上 / 空输出一律记环境错误、不计分；
  **评委回复解析不出来**记 `judge_parse_error`、**沙盒起不来**记 `tool_failure`，都不算模型答错。
- **代码必须在沙盒里跑**：IFEvalCode 会执行模型写的代码，走 macOS 自带 `sandbox-exec`（`src/benchmine/code_sandbox.py`）：
  断网（`deny network*`）、读权限默认全禁（只放行系统目录和临时目录）、禁止分叉、
  只能写一个跑完就删的临时目录。没有 `sandbox-exec` 的机器（非 macOS）**拒绝执行**并记环境错误，
  绝不退化成「在本机直接跑一段模型写的代码」。执行用的解释器可用 `public.ifevalcode.python_bin` 指定，
  留空时自动挑本机版本最高的系统 python3（不用 venv 里的，免得给 home 开口子）。
  这套 `code_sandbox.py` 只负责公开题里「跑一段模型写的代码」，和上一节私人改代码题的
  `sandbox.py`（PR #2，把 `pi` 做题进程和验收测试一起关进 Seatbelt、模型接口走本地代理）
  是两套独立代码；后者本轮只做加固，不因公开题停用而放宽。
- **WritingBench 的评委**默认使用 `configs/models.yaml` 的 `judge`。如需给这个套件单独指定模型、地址或密钥变量，可在 `public.writingbench_zh` 配置 `judge_model`、`judge_base_url`、`judge_api_key_env`。同一模型自评会被拒绝，同厂家不同模型会在日志和成绩单的 `judge_note` 标明。`BENCHMINE_ALLOW_SAME_VENDOR_JUDGE=1` 仅用于验证冒烟管道。
- **题库版本与区分度**：三档题量和公开题重复次数都进题库指纹；`compare --tier quick/default`
  会读本地 `runs/*.json` 里同版本六个模型的 `question_scores`，按 refresh 的规矩把全对/全错题扔掉，
  优先抽「有人对有人错」的题（不调用模型、不花额度）；决胜档不筛，题量翻倍全跑。
- **耗时**：「约 1 小时」是目标值，思考型模型或串行本地模型会明显更久，以命令开头打印的预计耗时为准。
  单个类目超过 `category_timeout_sec`（5400 秒）会整类作废，慢模型请加 `--category-timeout-min`。
- **判分器自己坏了不算答错**：IFBench 个别约束要用 `emoji` 包（现已列入依赖，正常装上就能判），
  IFEval 的分句检查要用 nltk 的 punkt 数据（跑 IFEval 前会自动备好）。万一判分器还是崩了
  （缺包、缺数据、分值读不懂），该题记 `tool_failure` 环境错误、不进分母，绝不当模型答错。

### 各档题量（新题库方案 v1）

快筛 `quick` 约 20 分钟，只用来淘汰明显掉队的模型，不做最终排名；
决胜 `--deep` 只跑对比档前三，所有题量翻倍、公开题也重复 3 次。题库不够时取全部。表中题数按五类全选、重复前计算，实际题量随用途选择。停用的 LiveCodeBench 不进入新成绩的总分。

| 类目 | 快筛 `--tier quick` | 对比（默认） | 决胜 `--deep` |
| --- | --- | --- | --- |
| GPQA Diamond | 6 | 80 | 160 |
| IFBench（IFEval 已并入） | 6 | 80 | 160 |
| WritingBench 中文 | 3 | 30 | 60 |
| C-Eval Hard | 8（8 科×1） | 32（8 科×4） | 64（8 科×8） |
| GraphWalks | 2 | 8 | 16 |
| 每个模型的公开题数上限 | 25 | 230 | 460 |
| 重复次数（公开题） | 1 | 1 | 3 |

私人题也按档位给量：快筛最少、对比维持原量、决胜翻倍。档位题量不会被
`configs/profile.yaml` 的时间预算裁剪，只有命令里写了 `--time-budget-min`、
`--budget-min` 或 `--budget-usd` 才会减题。

**私人改代码题抽哪几道（`plan.select_task_indices`）**：按目录名排序后「**老题等距抽 +
最新 4 道全留**」，不加随机；规则是整数运算，同一题库同一档位每次抽到的题完全相同。
大巫拍板「加题不换题」：默认档从 5 道改 **7 道**，原来抽中的 PC01/PC03/PC05 一道不换，
再把 PC06–PC09 四道新题全加进来；快筛口径不变（仍 2 道）。各档题数：
**快筛 2 道、对比 7 道、决胜 10 道（当前只有 9 道，即全取）、全量全部**。
当前共 9 道题（PC01–PC09）时，快筛抽 **PC01、PC09**，
对比抽 **PC01、PC03、PC05、PC06、PC07、PC08、PC09**，决胜/全量抽全部 9 道。
预计耗时按计划表的 `est_sec=120s/道` 算：改代码题快筛约 4 分钟、对比约 28 分钟
（7 道 × 2 次）；决胜档配置写 10 道 × 3 次，计划表估约 60 分钟，当前题库只有 9 道，
实际抽 9 道。这是预算估计，单题实际时间以超时上限（`timeout_sec=900`）为准；
默认档多 2 道题，整体计划耗时相应多约 8 分钟。
这条规则的名字 `CODING_SELECTION_RULE`、最新题数量 `CODING_NEW_TAIL` 和档位题数都算进题库指纹：
改规则/改题数就算换题，旧成绩不混比。**「老题不换」只在当前 9 道题的情况下成立**：
以后题库加到 10 道，默认档会变成 PC01/PC04/PC06–PC10，PC03/PC05 会被换掉——
默认档永远只留最新 4 道，其余名额在更老的题目里等距重算。

- **为什么没直接装 `inspect_evals`**：openbench 0.5.3 把 `inspect-ai` 钉死在 `==0.3.125`，
  而 `inspect_evals` 0.22+ 要求 `inspect_ai>=0.3.261`，装上去会把 openbench 的判分环境一起换掉；
  另外官方 IFEvalCode 的代码执行走 Docker 镜像（Apple Silicon 上要模拟 x86_64），
  与「必须在 macOS sandbox-exec 里跑」的要求冲突。所以这两个题库按官方数据源 + 官方判分口径
  自己实现（`src/benchmine/public_banks.py`），**不新增任何依赖**。
- **个人层**：客观题每题跑几次、每类测多少题，现在由**档位**决定（`configs/benchmarks.yaml` 的 `tiers`：对比档、决胜档、全量档所有题），取平均通过率；主观题经第三方评委对表后按要点和通过规则判分。
- **个人层输出额度更宽**：中文汇报、翻译、指令遵循、改代码这类长答案走
  `configs/benchmarks.yaml` 的 `personal_max_tokens`（默认 **32768**）；公开层用
  各模型配置里的 `max_tokens`（套件自己写了 `max_tokens` 时以套件为准）。之前本地千问 4 写长文汇报时，思考把 8192 额度
  吃光、正文只写出开头就被截断，评委按残段判 0 分——那是额度问题，不是模型答错。
  公开层原来写死 4096，同样会截断思考型模型（实测有样本光思考就用掉 4071/4096 token）。
  嫌太慢就改小这个数字（或在 `private/local.yaml` 里覆盖）。
- **计划写几次就真跑几次**：公开层重复几次只看 `public.repeats`（默认 1），
  `plan.py` 的计划表与 `run_public_suite` 的 epochs 读同一个数字，不会再出现「计划写 ×2 次、实际只跑 1 次」。
- **分数解读原则**：小样本抽样下单次运行存在 1 题级别的随机/评委边界波动属正常现象，**每项题少、单次有波动、应看多轮平均**；「环境错误」（网关 429、连不上、缺依赖）已单独统计，不计入分数（超时的题补跑一次，仍超时记 0 并单列），解读模型能力时只看真正测到的题。
- **降智体检**：`benchmine quick` 用一组永远不换的锚点题（默认 20 道）+ 一道画图题做快速体检。先用 `--baseline` 连跑 3 次量出正常波动范围（均值 ± 标准差），以后掉出 2σ 判「可疑」、掉出 3σ 判「降质」；同时逐题列出「以前对现在错」的题，并记下延迟、输出长度、思考长度、格式错误与拒答。因为 429 / 超时没测到的题在逐题对比里直接跳过，不算「以前对现在错」。
- **换题与题库版本**：公开题被模型训过就不准了，`benchmine refresh` 每季度拉新题、只留有区分度的（全对/全错的扔掉）、去重，然后给题库打版本号；当前版本是 **`2026.12.13-r7`**，授权受限的题只生成下载脚本。每次运行的成绩单和历史库都带版本号 + 题库指纹（按档位、题量、抽题规则、验收规则和题目内容算，题面/判分要点/验收测试改了也算换题），换题前后不混着比；成绩单只把**同版本同指纹**的模型放并排表，旧版成绩会单列提示不参与比较。
- **区分度筛题与旧版回退**：对比/快筛档只读本地 `runs/*.json` 的 `question_scores`，优先抽「有人对有人错」的题，不调用模型、不花额度。本轮没成绩时可回退到最近的旧版本，但只取题号 + 指纹一致的题作抽题顺序参考；旧成绩**绝不进分数、并排排名或决胜档选前三**。
- **沙盒起不来不算答错**：改代码题的隔离沙盒探测失败时，这一题记环境错误（`sandbox`），不会不隔离地跑。
- **测评工具故障不算答错**：`pi` 改代码时非零退出（429、超时、崩溃）记成环境错误（`tool_failure`），
  这一题作废不记分，不会把整个「改代码」类目拉到 0 分。
- **评委回复不可用也不算答错**：评委回来的话不是能读的 JSON（写到一半被截断、格式错、缺字段）时，
  先重问评委一次（`JUDGE_PARSE_RETRIES = 1`）；还不行就记成环境错误（`judge_parse_error`），
  在成绩单的「环境错误」里单独列出、不计分——否则会拿评委的毛病扣被测模型的分。
- **省额度三件套**：`--adaptive` 按本地历史库的区分度挑个人题（全对的题降权、全错的题排后）；
  `--budget-min` / `--budget-usd` 是预算模式（先砍贵且没区分度的可选类目，再减题，必测类目不会被砍没，
  装不下时会直接说「本次会超出预算」）；`--early-stop` 在两个模型分数区间分开后（分数 ± 类目波动）
  自动给后面的类目减题、跳过可选类目，成绩单里会记下“提前停”。
  减过题的类目标着实际题数（例如 `100.0%(5题)`），题数不同的类目不判「该用谁」，
  总分也只按大家都测到、题量又一样的类目算，保证比的是同一套题（整轮一类都没测到的模型不参与总分排名）。
- **网页报告**：`benchmine report` 从历史库生成一个自带样式、不联网的 HTML，含每个模型的趋势线
  （不同渠道用虚线分开，能看出哪条渠道缩水）、每类该用谁、以及环境错误统计。

---

## 五、第二版规划：自动挖本机会话出题（设计思路）

第一版先手动精选题库以保证判分基准绝对可靠；第二版计划增加「自动挖掘本机历史对话（如 Claude Code / pi / Orca 会话日志）」管线：
1. **日志采集与脱敏**：扫描本地会话文件，剥离路径、密钥、人名与隐私项目名，只保留任务意图、上下文摘要与最终验收状态。
2. **候选筛选与去重**：优先抽取「曾反复修改超过 2 轮才做对」「用户明确纠偏过」「或自带命令行测试/检查器验证」的真实对话片段。
3. **自动成题与入库**：由高阶模型把筛选出的会话改写成标准的 `instruction.md` / `tasks.yaml`（含自动提取的要点与程序校验规则），经人工抽检确认后进入 `private/` 题库，形成「日常干活越久、测评题库越贴合自己」的闭环。

## 贡献与授权

参见 [贡献指南](CONTRIBUTING.md)、[MIT 许可证](LICENSE)和[第三方声明](THIRD_PARTY_NOTICES.md)。
