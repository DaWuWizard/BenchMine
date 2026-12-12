# BenchMine 项目约定

BenchMine 用本机真实任务 + 公开基准比较模型：公开题在 `configs/benchmarks.yaml` 配档位，私人题只在未入库的 `private/` 下。日常用 `compare` 比模型、`quick` 查降智、`add` 挖题；长评测统一走 `launch`。

## 常用命令

```bash
# 测试（提交前必须全绿）
.venv/bin/python -m pytest tests

# 后台长评测：日志末尾自动写 EXIT= / ELAPSED_SEC= / FINISHED_AT=
./benchmine launch compare model-a model-b --log runs/compare.log
./benchmine launch run model-a --log runs/run.log

# 自动发现本机会话：只列元数据，不读正文
./benchmine sessions list --source claude pi
./benchmine add --from-session <session-id> --source pi
```

## 硬规矩

1. 私人题和 `private/` 下任何内容都不上传、不进 PR；真实成绩原始日志、密钥同样不上传。
2. 测评进行中不要改主目录配置（`configs/`、`private/` 的正在使用文件）；要改先停跑或复制工程。
3. 改计分规则必须有测试，并找人复核；计分口径变化要同时更新文档和题库指纹。
4. 改隔离沙盒（`src/benchmine/sandbox.py` 的私人改代码题，或 `code_sandbox.py` 的公开题）必须跨家族复核，不能放宽读/写/网络边界，也不能在探测失败时裸跑。
5. 模型走各自官方渠道配置（`configs/models.yaml` 或 `private/models.yaml`）。
6. 本机千问 Think 用 `xhigh`。
7. 会话自动导入只在用户明确 `--from-session` 后才读正文；正文先脱敏，且只能交本机模型（127.0.0.1）。
   元数据粗筛只流式数结构键、不驻留正文，指标只是近似值；按 ID 直接定位时最多读候选会话头部 200 个事件，不先扫全部会话。
   列表/体检/报告只输出元数据和原因码，不贴对话内容，不上传。
   未知主版本 `schema-unknown`、缺版本 `version-missing`、超限 `too-large`、坏行 `parse-partial` 都停手。
8. T3 Code/Orca SQLite、Antigravity、WorkBuddy 暂不接入，只在文档里列为后续。
