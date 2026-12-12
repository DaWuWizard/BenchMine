---
name: benchmine
description: 用 BenchMine 做本机模型测评与真实任务挖题。用户提到 setup/compare/history/report/add、模型对比、降智体检、从本机 Harness 对话自动挖题时触发；只在需要跑 BenchMine 命令时使用。
---

# BenchMine 使用路由

## 触发条件

- 用户要「比一比模型」「哪个模型适合我」「查降智」「看历次成绩/网页报告」。
- 用户要「从 Claude Code / Codex / pi / OpenClaw 的本机对话里找题」「自动导入会话」「`--from-session`」。
- 用户明确给了一个 JSONL 文件路径时走原来的 `add --from-chat`，不要启动自动发现。

## 命令串联

按顺序串，不要跳步解释一堆概念，直接跑；每步看输出再决定下一步。

1. 首次使用或用途变了：`./benchmine setup --yes`（需要交互就别加 `--yes`）。
2. 常规对比：`./benchmine compare <模型A> <模型B> [-y]`。
3. 回看成绩：`./benchmine history <模型>`；要趋势加 `--trend`。
4. 出网页报告：`./benchmine report <模型...>`；用户要看就用 `--open`。
5. 挖新题：
   - 用户给了单个文件：`./benchmine add --from-chat <文件> --task-model <本机模型>`。
   - 用户要自动发现：先 `./benchmine sessions list --source claude codex pi openclaw --limit 30`；
     必要时 `./benchmine sessions doctor --source <源>` 看原因码；
     用户选定 ID 后 `./benchmine add --from-session <id> --source <源> --task-model <本机模型>`。
   - 只想看候选列表先别落盘：加 `--list-only`。
6. 草稿写出来后停手，等用户人工复核；不要自动把草稿挪进正式题库或上传。

## 常见坑

- `sessions list` 只读元数据；不要在上面加任何「预览首条消息」的绕路。正文只在 `--from-session` 之后读，且先脱敏。
- 自动挖题只允许本机模型（`127.0.0.1`）；云端模型会在读正文前被 `assert_source_allowed` 拒绝，别试图绕过。
- 根目录来自环境变量（`CLAUDE_CONFIG_DIR` / `CODEX_HOME` / `PI_CODING_AGENT*` / `OPENCLAW_STATE_DIR` 等）。目录不存在就跳过，不要硬编码 `~`。
- Codex `.jsonl.zst` 缺解码器报 `needs-zstd`；未知版本报 `schema-unknown`，缺版本报 `version-missing`，文件/解压/单行超限报 `too-large`，坏行报 `parse-partial`。这些都停手，不要在群里贴原文。
- 列表按 mtime 取最新；根目录外的符号链接会被跳过。粗筛指标只是近似值；按 `--from-session` 定位时最多读候选会话头部 200 个事件，不会先扫全部会话。
- 多源同名会话用 `source:id` 消歧；归档/轮转重复交给 registry，不要人工猜哪份是真的。
- 草稿在 `private/session-import/`、权限 0600；私人题、真实日志、密钥都不上传、不进 PR。
- 本版不接 T3 Code/Orca SQLite、Antigravity、WorkBuddy；用户问到就说文档已列为后续，不要临时写通用 jsonl 扫描器。
