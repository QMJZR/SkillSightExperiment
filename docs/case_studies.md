# 代表性 Case Study 案例表（正例挽救与失败边界）

## Case 1：BigCodeBench 函数级 API 覆盖度挽救（路线 A 正例）
- **Query (`bigcodebench_00051`)**: Filters the input DataFrame based on specified 'Age' and 'Height' conditions and applies KMeans clustering. - If the filtered dataframe has less than 3  columns, add to it a column 'Cluster' with 0 for each row. - Otherwise, do a KMeans clustering (by Age and ...
- **推理期预测 API (`glm-5.3-flash`)**: `fit_predict, kmeans, scatter, xlabel, ylabel`
- **仅族先验 Rank-1（错误）**: `bigcodebench_013`（seaborn — Statistical Visualization Cookbook），API 覆盖度 = **`0.00`**
- **+函数级 API 后 Rank-1（Gold 挽救）**: `bigcodebench_024`（scikit-learn — Practical Reference for Preprocessing, Regression, Clustering, and Vectorization），API 覆盖度 = **`0.60`**

## Case 2：ToolQA 数据源错配由结构化功能槽挽救（路线 B 正例）
- **Query (`toolqa_00166`)**: What events does Phoebe have on 2022/12/19 in the agenda table?...
- **FM 技能**: `web_24140`（schedule），槽打分：`action=0.5, input=0.0, out=0.5 (slot=0.35)`
- **Gold 技能**: `toolqa_011`（Working with the Agenda Event Corpus: Aggregation and Population Queries），槽打分：`action=1.0, input=1.0, out=1.0 (slot=1.00)`

## Case 3：MedCalcBench 医学公式变体翻车（轻量级 LLM 槽打分边界）
- **Query (`medcalcbench_00764`)**: Patient Note: A 57-year-old female had been diagnosed as having HCV infection in 2008 in another hospital. Laboratory test showed that her serum and anti-HCV, and HCV ribonucleic acid (RNA) were positive in October 2010 at Kitasato University East Hospital. Th...
- **误判高分的 FM 技能**: `medcalcbench_006`（Ideal Body Weight），槽打分：`action=0.5, input=1.0, out=0.5 (slot=0.65)`
- **被低估的 Gold 技能**: `medcalcbench_007`（Adjusted Body Weight），槽打分：`action=0.0, input=0.0, out=0.0 (slot=0.00)`

## Case 4：严格族先验对跨族有效替代（FVA）的误伤权衡
- **Pair (`Q034B` / `theoremqa_00595`，任务 `theoremqa`)**: 有效替代技能 `champ_081`（Vieta's Formulas for Quadratic Equations，归属族 `champ`）
- **排名变化**: 基线 Rank **`2`** → 严格族先验后跌至 Rank **`28`**（改用 `nonweb_oof` 仅惩罚 web 类可完全避免该误伤）