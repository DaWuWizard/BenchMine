# examples/：示例自建题（写法示范）

这个目录里的题目**不是**任何人的真实工作任务，只是「一道自建题长什么样」的示范。
目的有两个：

1. 想自己出题的人，照着抄格式最快；
2. 仓库开源以后，别人能看到评分规则和检查程序的写法。

自己的真实题目请放在 `private/` 下（该目录已被 `.gitignore` 排除，不会进仓库）。
`benchmine add` 生成的新题默认也写进 `private/`；想让某道题开源时，手动把目录挪到这里即可。

## 五种题型对应的位置

| 题型 | 示例位置 | 判分方式 |
| --- | --- | --- |
| 改代码 | `examples/coding/example_bugfix/` | 跑 `task.toml` 里写的测试命令 |
| 指令遵循 | `examples/instruction_following/tasks.yaml` | 程序逐项校验（行数、字数、JSON 字段、禁用词……） |
| 中文汇报 | `examples/zh_report/tasks.yaml` | 独立评委按要点和通过规则判 |
| 中英互译 | `examples/translation/tasks.yaml` | 独立评委按要点和通过规则判 |
| 写曲谱 | `examples/music/example_song/` | 程序校验速度、声部、段落结构 |

## 出题的三条原则

1. **能程序判就别麻烦评委**：跑测试、对答案、查格式，都比让模型打分可靠。
2. **题面别泄露实现与测试**：改代码题只写需求，把原 PR 的测试文件留到判分时才注入。
3. **写清楚「算对」的条件**：`pass_rules` / `checks` 要能被机器执行，含糊的描述会让分数没有意义。

## 想开始出题

```bash
# 口述一个任务，引擎自动写出题面、评分规则和检查程序，并让参考模型试做一遍
./benchmine add --type instruction_following --describe "把客户邮件整理成固定字段的 JSON"

# 从本机的 PR 仓库或对话记录里挖题（只用本地模型处理，内容不出机器）
./benchmine add --type coding --from-repo ~/work/myrepo --pr 1234
```