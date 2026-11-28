# 问题二 · 日客流预测（2026-11）

全局共享树 + 城级局部残差自适应为主方案；回测中同时对照单城独立模型与 M2 尾端基线。算法为 LightGBM / XGBoost，策略为直接多步 / 递归多步。

## 目录

- `代码/`：特征、全局/局部/单城/M2、回测、预测、填表
- `资料/`：特征字典与口径说明
- `结果/`：回测对比、选模记录、11 月预测、`result1.xlsx`、表 1

## 口径开关

见 `代码/config.py`：

- `LABEL_POLICY=observed_only`：标签仅实测；补值只填滞后
- `USE_CLIMATE_WEATHER`：气候态天气

## 一键运行

```bash
cd B题/问题2/日客流预测/代码
python run_all.py
```

分步：

```bash
python backtest.py
python forecast.py
python fill_result1.py
```

依赖：`pandas` `numpy` `scipy` `lightgbm` `xgboost` `openpyxl` `scikit-learn`

## 择优规则

主指标：24 城等权 NMAE。并列时优先直接多步，再优先全局+局部 > 单城 > 全局。

## 看板

```bash
python 生成看板.py
```

打开 `结果/问题二预测看板.html`：选模对照、分城回测、表 1、各城 11 月预测曲线。
