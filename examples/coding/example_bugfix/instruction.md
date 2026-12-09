# 示例题面：给字符串工具加一个安全的截断函数

## 背景

仓库里有一个文本工具模块 `textutils.py`，目前只有 `slugify()` 一个函数。
现在需要在同一个模块里新增一个截断函数，供报告生成模块调用。

## 需求

在 `textutils.py` 中新增函数 `truncate(text, limit, suffix="…")`：

1. `text` 长度不超过 `limit` 时，原样返回（不做任何改动）。
2. 超过 `limit` 时，返回前 `limit - len(suffix)` 个字符加上 `suffix`；
   如果 `limit - len(suffix) <= 0`，只返回 `suffix`。
3. `limit` 必须是正整数；传 0、负数或非整数时抛 `ValueError`。
4. `text` 为 `None` 时返回空字符串 `""`。
5. 函数要写文档字符串，说明参数和返回值。

## 约束

- 不要引入第三方依赖，只用标准库。
- 不要改动已有的 `slugify()` 函数的行为。
- 不要修改 `tests/` 下的任何文件（验收测试由评测程序注入）。

## 验收

评测会在改完代码后注入验收测试并执行
`.venv/bin/python -m pytest tests/test_truncate.py -q`，全过即算完成。