# 问题四 · 城市运营分型（54 城）

复用问题三截面指标与升降期增长率，对 **54 城（除珠海；缺口城单独标记）** 做运营分型：主模型 **K-means++**，对照 **Ward**；输出类型画像与差异化建议草稿。

## 目录

- `代码/`：特征加载、预处理、聚类、选 K、稳健性、解释
- `资料/`：口径说明
- `结果/`：特征表、选 K、分型名单、中心、稳健性、分析要点、HTML 看板

## 一键运行

```bash
cd B题/问题4/城市运营分型/代码
python run_all.py
```

看板：

```bash
cd B题/问题4/城市运营分型
python 生成看板.py
```

打开 `结果/问题四分类看板.html`。

## 特征（方案 A）

`rho`、`mileage`、`pop`、`age_years`、`density`、`avg_growth` → Z-score；`|r|≥0.85` 去冗余后实际入模列以 `结果/冗余处理说明.md` 为准。

## 定 K

扫描 \(K=2\ldots8\)：Silhouette / SSE / CH / DB；冲突时在 \(\{3,4,5\}\) 内取 Silhouette 最优。正式标签为 K-means++。

依赖：`pandas` `numpy` `scipy` `scikit-learn` `matplotlib`
