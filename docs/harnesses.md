# 用已登录的 Harness 跑公开文本评测

先按 Harness 自己的方式登录，再从 BenchMine 发现 CLI、查看模型或试答一道合成题。

```bash
./benchmine harness list
./benchmine harness models pi
./benchmine harness smoke pi
./benchmine harness smoke pi --model <provider/model> --thinking high
./benchmine setup --yes --harness pi
```

交互式 `setup` 也会列出已安装的 Harness。模型 ID 留空时使用 CLI 当前默认模型。显式模型可从 Pi 的模型列表复制。`smoke` 只发一道内置题，输出是否答对和可取得的 token 用量。CLI 自己访问原有登录状态，BenchMine 无需 API Key 或凭据文件。

```bash
./benchmine compare --harness pi --only ifbench --max-tasks 3 --yes
./benchmine launch compare <api-alias> --harness pi <provider/model> high --only gpqa_diamond --yes
```

`--harness CLI [模型 ID [思考档]]` 可以重复使用，也可以与 API 模型别名混合。第一批类目是 GPQA Diamond、IFBench 和 C-Eval Hard，沿用原公开套件的抽样、判分和最低有效题数。混合对比也使用同一份公开文本计划。Harness 分数沿用 CLI 的采样与输出上限，JSON 和 Inspect 日志记录可取得的 token 用量。子进程错误、超时和截断归为环境错误。

混合对比采用 `private/local.yaml` 生效后的公开套件开关和 `runs_dir`。`history` 和 `report` 读取同一个结果目录。API 的 `.env` 只影响 API 配置，Harness 的查找路径、环境和原生登录目录在读取 `.env` 前固定。`compare` 收到 SIGINT 或 SIGTERM 会取消活动的 Harness 请求并清理进程组。后台 `launch` 收到 SIGTERM 后会写入 `EXIT=143`。

每个样本在新进程与空临时目录里答题。Pi 以 RPC 读取新会话状态、提交一条文本请求、提取最终 assistant 文本。它会禁用内置工具、扩展、MCP、技能、模板、全局和项目提示文件及会话保存。Pi 保留原生登录与模型配置，适用信任当前安装及其提供商配置的场景。Pi 的内置模型标签和临时目录信息会随测试提示一起发送。首批评测只用公开题库。用户可在运行 JSON、Markdown、`history` 和 `report` 回看 Harness 名称、版本、实际模型、有效思考档及模式。终端输出中的 `harness-…` 别名可直接传给 `history` 或 `report`。

| CLI | 验证范围 | 状态 |
| --- | --- | --- |
| Pi 1.10.0 | 官方 CLI 帮助、结构化模型列表与空会话状态、现有认证的一条合成请求 | 答案匹配，返回 token 用量 |
| Codex 0.177.3 | `login status` 确认 ChatGPT 登录，检查 `exec --json`、`--ephemeral`、`--ignore-user-config` 及捆绑模型工具配置 | 该版本 CLI 无可验证的全工具关闭模式。已拒绝发送题面。 |
| Claude Code 2.1.346 | `auth status --json` 确认 OAuth，实测 `--bare`、`--restricted` 和空 `--setting-sources` 舍弃了此处的 OAuth，`--safe-mode` 可保留 OAuth | `--safe-mode` 仍保留组织托管钩子，`--settings` 不能覆盖。已拒绝发送题面。 |

参考实现和选项：[Pi CLI](https://github.com/earendil-works/pi)、[Codex 工具注册](https://github.com/openai/codex/blob/rust-v0.177.3/codex-rs/core/src/tools/spec_plan.rs)、[Claude Code CLI](https://code.claude.com/docs/en/cli-reference)、[Claude Code 托管钩子](https://code.claude.com/docs/en/hooks#disable-or-remove-hooks)。

## 接入 Qwen Code 或 Kimi Code

在 `src/benchmine/harnesses/` 实现 `Adapter` 的三个方法。`models()` 返回安全的 CLI 模型 ID。`resolve()` 只探测 CLI 与最终生效的模型和思考档，返回 `Identity`。`complete()` 接受单条用户文本和评测系统指令，在显式超时内返回 `CompletionResult`。评测编排、取消信号、失败归类、评分和历史由现有路径处理。

在 `inspect_install()` 注册核验过的版本和能力，保留未知版本的拒绝分支。用供应商提供的非交互 JSON/RPC 协议确认单轮、无工具、无额外上下文、无 MCP/插件、无会话持久化，再提取最终文本和用量。失败只返回固定原因码。先用假 CLI 覆盖缺功能、取消、异常退出及输出过滤，再用当前原生登录状态答一条合成题。代码评测及私人会话挖题继续使用各自的既有入口。

给 #123 的适配器入口复用 `ProcessScope`。在 `NATIVE_ENV` 登记所需的原生配置目录变量。把 `inspect_install()` 收到的 `scope` 传入适配器，再通过 `scope.start(argv, timeout=…, cancel=…)` 运行版本探测、模型解析和答题进程。该接口沿用入口捕获的环境，合并命令级和单次请求取消信号，并在退出前跟踪进程组和临时目录清理。
