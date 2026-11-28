# 问题四 · 54 城运营分型 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans (inline) or subagent-driven-development. Steps use checkbox (`- [ ]`) syntax.

**Goal:** 复用问题三 6 指标，对 54 城做 K-means++ 主分型 + Ward 对照，输出选 K、稳健性、HTML 看板与类中心解释。

**Architecture:** 只读问题三 `关联_截面样本.csv` 与 `升降期名单.csv` → 拼截面 → Z-score + 相关去冗余 → K=2..8 扫描 → 定 K → 稳健性 → 解释表 + 单页 HTML。目录对齐问题 2/3。

**Tech Stack:** pandas, numpy, scipy, scikit-learn, matplotlib（SVG 内嵌 HTML）

## Global Constraints

- 特征 ⊆ `{rho, mileage, pop, age_years, density, avg_growth}`；相关 |r|≥0.85 可剔除
- 主模型 K-means++；对照 Ward；K∈[2,8]；定 K 以 Silhouette 为主，冲突时取 K∈{3,4,5}
- 雷达图 z-score 中心；表格原始尺度中心
- 不修改问题三文件；不提交 git（除非用户要求）
- 路径根：`B题/问题4/城市运营分型/`

## File Map

| 文件 | 职责 |
|---|---|
| `代码/config.py` | 路径、阈值、种子 |
| `代码/load_features.py` | 拼 6 指标截面 |
| `代码/preprocess.py` | Z-score、相关、去冗余 |
| `代码/cluster_models.py` | K-means++ / Ward / 指标 / 对齐 |
| `代码/select_k.py` | 定 K |
| `代码/robustness.py` | 扰动、留一、子集 |
| `代码/interpret.py` | 中心、名单、分析要点 |
| `代码/run_all.py` | 流水线 |
| `生成看板.py` | HTML |
| `README.md` / `资料/口径说明.md` | 入口与口径 |

---

### Task 1: 脚手架 + 特征加载 + 预处理

**Files:** Create `config.py`, `load_features.py`, `preprocess.py`, `资料/口径说明.md`

- [ ] **Step 1:** 写 `config.py`（ROOT/Q3 结果路径、FEATURE_COLS、CORR_THRESHOLD=0.85、K_RANGE=2..8、RANDOM_STATE=20261128、NOISE_SIGMA=0.05、N_PERTURB=20）
- [ ] **Step 2:** 写 `load_features.py`：merge 截面与升降期；缺失行记入 `dropped`；返回 `raw_df`
- [ ] **Step 3:** 写 `preprocess.py`：相关矩阵、按规则去冗余、Z-score；返回 `X_std`, `kept_cols`, `corr`, `dropped_feats`
- [ ] **Step 4:** 手工跑加载：`python -c "from load_features import load_city_features; ..."` 期望入模城 ≥50

### Task 2: 聚类、选 K、对照对齐

**Files:** Create `cluster_models.py`, `select_k.py`

- [ ] **Step 1:** `scan_kmeans` / `scan_ward`：对每个 K 算 silhouette、inertia/SSE、CH、DB 与 labels
- [ ] **Step 2:** `align_labels(ref, other)`：匈牙利对齐；`ari_and_agree`
- [ ] **Step 3:** `select_k(metrics_df)`：按设计 §3 定 K，写 `定K记录.json`

### Task 3: 稳健性 + 解释 + run_all

**Files:** Create `robustness.py`, `interpret.py`, `run_all.py`

- [ ] **Step 1:** 扰动 / 留一 / 无 growth / 无 density；输出稳健性 CSV
- [ ] **Step 2:** 类中心（原始+z）、分型名单（含 phase 占比）、`分析要点.md` 机理草稿
- [ ] **Step 3:** `run_all.py` 串起全流程并落盘结果文件
- [ ] **Step 4:** 运行 `python run_all.py`，确认结果目录文件齐全

### Task 4: HTML 看板 + README

**Files:** Create `生成看板.py`, `README.md`；更新 `B题/README.md` 链接

- [ ] **Step 1:** 看板：选 K 折线、PCA 散点、树状图、雷达图、表格（风格对齐问题三）
- [ ] **Step 2:** README 一键命令；B 题索引加入问题 4
- [ ] **Step 3:** 运行看板生成并目视检查 HTML

---

## Spec coverage

| Spec 节 | Task |
|---|---|
| §2 特征预处理 | T1 |
| §3 模型选 K | T2 |
| §4 稳健性 | T3 |
| §5 可视化解释 | T3–T4 |
| §6 产物 | T3–T4 |
