"""FM taxonomy over the 75 confirmed FM pairs in the pilot audit.

Categories are assigned by reading the query, skill name, and GLM reason.
One primary type per pair. This is analyst categorization, not a second
human annotation.
"""
import os

import pandas as pd

AUD = r"C:\Users\22644\Desktop\NLP学习\实验推进\outputs\audit_20261123"

TYPE = {
    # A. 数据源 / 平台错配：技能操作的是另一个数据库、网站或平台
    "Q011A": "A_source", "Q011B": "A_source", "Q011E": "A_source",
    "Q015E": "A_source", "Q018D": "A_source", "Q022B": "A_source",
    "Q025A": "A_source", "Q079B": "A_source", "Q089B": "A_source",
    "Q089D": "A_source",

    # B. 核心 API / 库用法缺失：缺具体函数、类或调用方式
    "Q003A": "B_api", "Q012A": "B_api", "Q020E": "B_api", "Q026C": "B_api",
    "Q027C": "B_api", "Q027D": "B_api", "Q036B": "B_api", "Q037B": "B_api",
    "Q047B": "B_api", "Q053B": "B_api", "Q055C": "B_api", "Q062D": "B_api",
    "Q067B": "B_api", "Q076D": "B_api", "Q076E": "B_api", "Q085A": "B_api",
    "Q085D": "B_api", "Q088A": "B_api", "Q093E": "B_api", "Q095A": "B_api",
    "Q095C": "B_api", "Q095E": "B_api", "Q099B": "B_api",

    # C. 计算步骤 / 公式缺失：方法对路，但缺关键推导或中间步骤
    "Q004B": "C_step", "Q004C": "C_step", "Q007A": "C_step", "Q016E": "C_step",
    "Q017A": "C_step", "Q017C": "C_step", "Q043B": "C_step", "Q044C": "C_step",
    "Q044D": "C_step", "Q046C": "C_step", "Q056C": "C_step", "Q059A": "C_step",
    "Q060A": "C_step", "Q060C": "C_step", "Q060E": "C_step", "Q063D": "C_step",
    "Q066B": "C_step", "Q077A": "C_step", "Q080B": "C_step", "Q080D": "C_step",

    # D. 方法 / 算法错配：用了另一个公式、规则或算法
    "Q029D": "D_method", "Q032D": "D_method", "Q038D": "D_method",
    "Q038E": "D_method", "Q050B": "D_method", "Q064A": "D_method",
    "Q070A": "D_method", "Q075D": "D_method", "Q091E": "D_method",

    # E. 泛化说明：只有角色定义、流程清单或最佳实践，没有可执行代码
    "Q026A": "E_generic", "Q036C": "E_generic", "Q037C": "E_generic",
    "Q037E": "E_generic", "Q047A": "E_generic", "Q047D": "E_generic",
    "Q052A": "E_generic", "Q085B": "E_generic", "Q095D": "E_generic",
    "Q099D": "E_generic",

    # F. 输出契约错配：能做事，但返回类型 / 格式不对
    "Q012B": "F_output", "Q052B": "F_output", "Q088E": "F_output",
}

NAME = {
    "A_source": "数据源/平台错配",
    "B_api": "核心 API/用法缺失",
    "C_step": "计算步骤/公式缺失",
    "D_method": "方法/算法错配",
    "E_generic": "泛化说明",
    "F_output": "输出契约错配",
}

# 能否用表层规则（实体/方法名/约束词）处理
RULEABLE = {
    "A_source": "部分（需要可靠的实体识别，上一版误伤严重）",
    "B_api": "几乎不能（需要代码级 API 理解）",
    "C_step": "少量（仅方法名显式的 case）",
    "D_method": "部分（方法名/约束词可抓）",
    "E_generic": "可以（检测有无可执行代码）",
    "F_output": "可以（检测返回类型声明）",
}

df = pd.read_excel(os.path.join(AUD, "pilot500_fm_audit_completed.xlsx"))
df["fm"] = df["fm"].astype(str).str.lower().str.strip()
f = df[df["fm"] == "yes"].copy()
f["fm_type"] = f["pair_id"].map(TYPE)
f["fm_type_name"] = f["fm_type"].map(NAME)
f["ruleable"] = f["fm_type"].map(RULEABLE)

missing = f[f["fm_type"].isna()]
if len(missing):
    print("UNCLASSIFIED:")
    print(missing[["pair_id", "skill_name"]].to_string(index=False))

cols = ["pair_id", "task", "rank_dense", "skill_name", "fm_type", "fm_type_name", "ruleable", "missing_type"]
out = f[cols].copy()
out.to_csv(os.path.join(AUD, "fm_taxonomy_pilot75.csv"), index=False, encoding="utf-8-sig")

print("classified", f["fm_type"].notna().sum(), "/", len(f))
print()
tab = f["fm_type_name"].value_counts()
print("=== taxonomy distribution ===")
for k, v in tab.items():
    print(f"{k:16s} {v:3d}  {v/len(f)*100:5.1f}%")
print()
print("=== by task ===")
ct = pd.crosstab(f["task"], f["fm_type_name"])
print(ct.to_string())
print()
print("=== missing_type x fm_type ===")
print(pd.crosstab(f["missing_type"], f["fm_type_name"]).to_string())
