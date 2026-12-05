# API 覆盖度实验（负结果）

日期：2026-12-05
范围：bigcodebench 1,140 query
代码：`api_coverage_diagnose.py`

## 1. 设想

bigcodebench 的 query 自带代码骨架：

```python
import pandas as pd
import matplotlib.pyplot as plt
from random import randint
def task_func(num_rows=5, rand_range=(0, 100)):
```

需要的模块是显式写出来的。可以做一个覆盖度检查：query import 的模块，skill 正文覆盖了几个。覆盖度低的降权。

## 2. 结果

按模块级匹配（`import X` / `from X` / `X.`）：

| 组 | n | 覆盖度均值 | 中位数 |
|---|---:|---:|---:|
| gold | 3,151 | 0.501 | 0.50 |
| 核心 API 缺失（FM） | 23 | 0.318 | 0.40 |
| 泛化说明（FM） | 10 | 0.083 | 0.00 |
| 输出契约错配（FM） | 3 | 0.333 | 0.50 |

gold 的覆盖度分布：

| 覆盖度 | gold 数量 | 占比 |
|---|---:|---:|
| 0 | 534 | 16.9% |
| (0, 0.5] | 1,432 | 45.4% |
| (0.5, 1) | 516 | 16.4% |
| 1.0 | 669 | 21.2% |

## 3. 为什么失败

1. **gold 自己也只有 0.5 覆盖**。很多 gold 技能给的是代码片段，正文里没有 `import` 语句，但功能是完整的。
2. **query 的 import 不等于完整需求**。骨架只列了必要的库，实现还需要更多 API，覆盖度无法反映"缺哪一个关键调用"。
3. **模块名匹配太粗**。`random`、`math` 这种短名容易误匹配，而真正区分 FM 的是函数级调用（`gethostbyaddr`、`Api.add_resource`）。

区分度只有 0.18（0.50 vs 0.32），不足以做重排。

## 4. 结论

模块级 API 覆盖度不能作为 bigcodebench 的功能信号。要做这件事，需要：

- 函数级 API 提取（AST 或 LLM），而不是模块名；
- 或者直接判断"这段代码能否通过 query 给的单测"。

两者都超出规则方法的范围，属于 stage 2 的能力级问题。

这个负结果进一步确认：**结构信号只能解决 stage 1，stage 2 需要真正的代码理解**。

## 5. 复现

```bash
python code/pilot/api_coverage_diagnose.py
```
