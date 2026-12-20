# 因果 AI 智能投研 · 实习成果代码集

按实习总结汇报 PPT（`整理.pptx`）的四大成果板块整理的研究代码，覆盖**领先因子筛选 → 因果发现 → 研报复现 → 极值因果**四条主线，涉及 EMD 时滞匹配、PCMCI / lingam 因果发现、黄金定价方程复现、CTC 因果尾系数等方法。

> 本仓库是**代码归档与索引**，数据文件、R 脚本仍位于本地实习目录，未随仓库发布；运行前请先按 [环境与数据](#环境与数据) 配置。

## 成果概览

| 板块 | 汇报 PPT 页码 | 主要内容 | 代码 |
|---|---|---|---|
| 01 领先因子筛选 | 2–10 | EMD 分解 + 转折点/时滞匹配，8 个资产（澳元美元、沪深300、伦敦金、美债10Y、美元人民币、美元日元、欧元美元、中债10Y）的领先因子结果 | `FactorSelectionEMD2.py` + 2 个 notebook |
| 02 因果发现 | 12–23 | 模拟真实结构与 PCMCI 完整因果图、不同 `cum-lag` / p 值下的因果发现结果 | `商品属性.ipynb`、`货币属性.ipynb` |
| 03 研报复现 | 25–30 | 浙商研报《黄金定价框架演进的新范式》复现、秩序重构模型与拟合 | `黄金定价框架-20251017.ipynb`、`秩序重构.ipynb` |
| 04 极值因果 | 32–40 | hVAR/NAAR 模型假设、CTC 因果尾系数、柯西分布数值实验、黄金真实数据检验 | `CTCvsCTC_OPT.ipynb`、`黄金_CTC.ipynb` |

## 目录结构

```
.
├── README.md
├── .gitignore
├── 01_领先因子筛选/
│   ├── FactorSelectionEMD2.py      # 核心算法库（被同目录 notebook 引用）
│   ├── 黄金.ipynb                  # 伦敦金领先因子实验
│   └── 欧元美元.ipynb              # 欧元美元领先因子实验
├── 02_因果发现/
│   ├── 商品属性.ipynb              # 宏观维度-金融属性 + lingam/PCMCI
│   └── 货币属性.ipynb              # 宏观维度-货币属性 + lingam/PCMCI
├── 03_研报复现/
│   ├── 黄金定价框架-20251017.ipynb  # 浙商研报黄金高级公式模型（反推 K）
│   └── 秩序重构.ipynb              # 秩序重构模型与拟合
└── 04_极值因果/
    ├── CTCvsCTC_OPT.ipynb         # CTC 与 CTC_OPT 数值实验对比
    └── 黄金_CTC.ipynb              # 真实数据极端因果检验
```

## 环境与数据

**Python 包**：`pandas`、`numpy`、`matplotlib`、`plotly`、`scipy`、`scikit-learn`、`joblib`、`PyEMD`、`cif`、`lingam`、`tigramite`、`graphviz`、`statsmodels`、`rpy2`。

**R 环境**（仅 04 板块需要）：R 4.4.1 + `ggplot2` 等包，通过 `rpy2` 设置 `R_HOME` 并将 `bin\x64` 加入 PATH。依赖的 R 脚本：`CTC.R`、`CTC_OPT.R`、`extreme_tools.R`、`hypothesis_test.R`。

**数据文件**：代码中使用本机绝对路径，换环境需改为本地对应路径（仓库不含数据）。

| 数据 | 用于 |
|---|---|
| `xauusd.csv` | 秩序重构、黄金定价框架 |
| `usdjpy.csv` | 领先因子实验 |
| `london_gold.csv`、`all_gold_factors_emd.csv` | 黄金领先因子 |
| `GLD_Optix_data.csv`、`GVZCLS.csv` | 黄金 CTC 真实数据 |

## 模块详解

### 01 领先因子筛选（PPT 第 2–10 页）
`FactorSelectionEMD2.py`（1403 行）是板块核心库，包含 EMD 经验模态分解、转折点检测 `Detect_Tp_of_Time_Series`、双序列时滞匹配 `Match_Tp_of_Two_Series`、领先因子筛选 `indicator_filteration_EMD`、因子合成 `ind_composition`、滚动加权 `rolling_compute_weights` 等 20 余个函数。`黄金.ipynb` / `欧元美元.ipynb` 是调用它的具体资产实验入口（含 plotly 可视化），分别对应第 5 页「伦敦金」和第 9 页「欧元美元」。

### 02 因果发现（PPT 第 12–23 页）
两个 notebook 结构一致：先按宏观维度整理因子（金融属性：美债利率、CPI、PMI、非农、失业率、OECD 工业产出；货币属性：美元指数、USDJPY、USDCNY、EURUSD、EURGBP、美德/德法利差），再用 lingam 建立因果模型并查看系数矩阵，最后用因果连接矩阵构造滑动窗口预测并计算评价指标。主要依赖 `tigramite`(PCMCI)、`lingam`、`cif`、`PyEMD`、`timino_wrapper`。

### 03 研报复现（PPT 第 25–30 页）
`黄金定价框架-20251017.ipynb` 复现黄金高级公式模型，核心是**美元不信任程度 K 的内生化**：`ab_from_X` 拆分基线与调节项、`solve_K_timevarying` 反推隐含 `Kt`、`detect_nonstationary_points` + `normalize_nonstationary_points` 做 ADF/KPSS 平稳性检验并以非平稳分量构造数据驱动 K。与 `整理.docx` 第 1 节（回归结果表 4/表 5，R² 0.945 → 0.983）一一对应。`秩序重构.ipynb` 用 `sma` 平滑 + PCMCI/lingam/statsmodels 完成秩序重构拟合。

### 04 极值因果（PPT 第 32–40 页）
`CTCvsCTC_OPT.ipynb` 通过 `rpy2` 调用 R，加载 `CTC.R` / `CTC_OPT.R`，含 `ctc_opt`、`ctc_opt_both`、`hypothesis_test` 及 `TimeSeriesModelGenerator`、`AdversarialDataGenerator`、`compare_all_noise_types` 等实验生成器，对应柯西分布数值实验（滞后 6 期 CTC X→Y = 0.9153）。`黄金_CTC.ipynb` 加载 `extreme_tools.R`，封装 `pccf_R`、`cross_extremogram_R`、`plot_stem`、`ctc_opt`，对黄金 & CVZVLS、黄金 & GLD Optix 做真实数据检验。

## 建议复现顺序

1. `01_领先因子筛选` —— 保证 `FactorSelectionEMD2.py` 在同目录可 import，用 `欧元美元.ipynb` 验证筛选流程。
2. `02_因果发现` —— 需先配置 `tigramite` / `lingam` / `timino_wrapper`。
3. `03_研报复现` —— 依赖 `xauusd.csv`，结果可与 `整理.docx` 表 4/表 5 对照。
4. `04_极值因果` —— 最后运行，需先装好 R 4.4.1 与 `rpy2` 并确认 R 脚本路径。

## 说明

- 代码按 `整理.pptx` 目录页的四大板块归类，板块与 PPT 页码一一对应，便于对照汇报材料查阅。
- 部分 notebook 内嵌大量运行输出（如 `黄金.ipynb` 约 35.9 MB），归档时保留原样以便查看结果。
- `黄金.ipynb` 引用 `FactorSelectionEMD`，而库文件为 `FactorSelectionEMD2.py`，两者版本不同，复现时需确认。
