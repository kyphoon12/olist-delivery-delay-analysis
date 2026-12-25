# Olist 电商订单履约时效分析与延迟风险预测

> 基于 Olist 巴西电商公开订单数据（约 10 万笔订单、9 张表）的订单履约时效分析与延迟风险预测：
> 探索性数据分析 → 防泄漏特征工程 → 多模型对比（逻辑回归 / 决策树 / 随机森林 / LightGBM）→ 阈值-代价决策 → 卖家风险分层与延迟天数回归。

![Python](https://img.shields.io/badge/Python-3.13-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-orange)
![LightGBM](https://img.shields.io/badge/LightGBM-4.7-green)

## 项目亮点

- **数据规模**：9 张表、52 个字段、约 155 万行；清洗后建模样本 **96,267 笔订单**，其中延迟 **6,531 笔（6.78%）**。
- **延迟主要卡在在途**：延迟订单在途中位 **26.2 天**（准时 6.95 天），备货交运 3.5 天 vs 2.15 天，审核环节几乎无差别。
- **空间因素最明显**：≤100 km 订单延迟率 4.5% → >2000 km 12.1%；跨州 8.1% vs 同州 4.5%。
- **延迟的代价**：延迟订单平均评分 **2.27 星**（准时 4.29 星），差评率 **60.9%**（准时 9.2%）。
- **模型效果**：仅使用 25 个下单时点特征，LightGBM 测试集 **PR-AUC 0.259 / ROC-AUC 0.795**（约为随机基线 0.068 的 3.8 倍）。
- **预警阈值**：按"漏报代价:误报代价 = 5:1"在 OOF 概率上选出阈值 0.69 —— 只预警 10.4% 的订单，命中 27.7%、覆盖 42.3% 的延迟订单。
- **卖家分层**：订单量 ≥ 30 的 612 个卖家中，79 个为显著高风险（Wilson 95% 置信区间），占 17.6% 的订单、贡献 30.7% 的延迟订单。
- **延迟天数回归**：最优 MAE 4.77 天（中位数基线 6.78 天），用于估计偏差幅度、设置承诺日缓冲。

## 数据集

本项目使用 **Brazilian E-Commerce Public Dataset by Olist**（Kaggle）：

- 地址：<https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce>
- DOI：<https://doi.org/10.34740/KAGGLE/DSV/195341>
- 许可证：CC BY-NC-SA 4.0

数据包含 2016–2018 年约 10 万笔订单，9 个 CSV 文件：订单、订单明细、支付、评价、客户、商品、卖家、地理位置、品类翻译。
由于体积与许可证原因，**原始数据不随仓库分发**，请从 Kaggle 下载后将 9 个 CSV 放到 `data/raw/olist/` 目录。

## 方法概览

![技术路线图](figures/fig01_technical_roadmap.png)

1. **数据体检与清洗**（`01`、`02`）：核对 9 个文件的行数/缺失/重复；只保留已签收且时间完整的订单，剔除 188 条时序异常 → **96,267 单**。
2. **延迟口径**：预计送达日期只有日期（无时分），故按日期比较——签收日期晚于预计送达日期才算延迟（当天送达算准时）。
3. **订单级宽表与特征工程**（`02`）：订单明细按 `order_id` 聚合；地理表按邮编取经纬度中位数并用 Haversine 公式计算距离；构造 **25 个下单时点可得特征**（时间、承诺时效、订单/商品、支付、地理、类别）。
4. **防数据泄漏**：签收/交运时间、分段时长、是否超发货截止时间、评价分数等事后字段一律不入模，并用断言校验；全部预处理封装在 Pipeline 中，只在训练数据上拟合。
5. **建模与评估**（`04`、`05`）：随机分层 80/20 划分 + 5 折分层交叉验证；对比逻辑回归、决策树、随机森林、LightGBM，并做 SMOTE 与 class_weight 对照实验；用 OOF 概率做阈值-代价分析、累计增益与置换重要性分析；另按 2018-05-01 做时间划分稳健性检查。
6. **拓展分析**（`06`、`07`）：卖家履约风险分层（Wilson 95% 置信区间 + 漏斗图）与延迟天数回归（Linear / Ridge / RandomForest / LightGBM Huber）。

### 模型对比（测试集 19,254 单，阈值 0.5）

| 模型 | 交叉验证 PR-AUC | 测试集 PR-AUC | 测试集 ROC-AUC | F1@0.5 |
|---|---|---|---|---|
| Dummy（全判准时） | — | 0.068 | 0.500 | 0.000 |
| 逻辑回归 | 0.157 ± 0.006 | 0.158 | 0.714 | 0.211 |
| 决策树 | 0.170 ± 0.007 | 0.171 | 0.733 | 0.230 |
| 随机森林 | 0.251 ± 0.005 | 0.255 | 0.786 | 0.291 |
| LightGBM | 0.251 ± 0.009 | **0.259** | **0.795** | 0.281 |

### 关键图表

| 履约三段耗时对比 | 延迟天数与评分 |
|---|---|
| ![fig03](figures/fig03_stage_duration_boxplot.png) | ![fig08](figures/fig08_delay_vs_review.png) |
| **ROC / PR 曲线** | **累计增益图** |
| ![fig10](figures/fig10_roc_pr_curves.png) | ![fig14](figures/fig14_cumulative_gains.png) |
| **卖家履约风险漏斗图** | **技术路线图**（见上） |
| ![fig15](figures/fig15_seller_funnel.png) | ![fig05](figures/fig05_distance_late_rate.png) |

更多图表见 `figures/` 目录（图1–图16 + 补充图）。

## 项目结构

```
olist-delivery-delay-analysis/
├── README.md
├── LICENSE                     # MIT（代码）
├── requirements.txt            # Python 依赖
├── .gitignore
├── data/
│   ├── raw/olist/              # 原始 9 个 CSV（需自行下载，不入库）
│   └── processed/              # 清洗后宽表与结果表（notebook 生成，不入库）
├── notebooks/                  # 分析代码（按顺序运行）
│   ├── 01_data_check.ipynb
│   ├── 02_preprocess.ipynb
│   ├── 03_eda.ipynb
│   ├── 04_model.ipynb
│   ├── 05_eval_threshold.ipynb
│   ├── 06_seller_risk.ipynb
│   └── 07_delay_regression.ipynb
├── figures/                    # 图表（300 dpi PNG）
├── reports/
│   ├── 课程设计报告书.docx      # 课程设计报告（15 页，已去除含个人信息的封面）
│   └── 报告通俗解读.md          # 报告的大白话导读
├── docs/
│   ├── 项目计划书.md
│   ├── 术语与方法手册.md
│   └── course_materials/       # 课程任务书、评分标准、报告模板
└── references/
    └── olist/                  # 数据集官方说明配图（数据模式图等）
```

## 快速开始

```bash
git clone https://github.com/kyphoon12/olist-delivery-delay-analysis.git
cd olist-delivery-delay-analysis
pip install -r requirements.txt
```

1. 从 Kaggle 下载 Olist 数据集（见上），把 9 个 CSV 文件放入 `data/raw/olist/`；
2. 用 JupyterLab / VS Code 打开 `notebooks/`，按编号 **01 → 07** 顺序运行；
3. 中间结果写入 `data/processed/`，图表写入 `figures/`；全项目固定 `random_state=42`。

| 阶段 | Notebook | 内容 |
|---|---|---|
| 数据体检 | `01_data_check.ipynb` | 9 个文件的行数/字段缺失/重复/时间/分布检查，对应报告表1、表2 |
| 数据准备 | `02_preprocess.ipynb` | 清洗、时间派生、订单级聚合、25 个特征、防泄漏断言（报告表3、图1） |
| 探索性分析 | `03_eda.ipynb` | 三段耗时、时间/空间/品类/卖家维度、延迟对评分的影响、统计检验（图2–图9） |
| 建模对比 | `04_model.ipynb` | 划分、Pipeline、5 折 CV、Dummy/逻辑回归/决策树/随机森林/LightGBM、SMOTE 对照 |
| 评估决策 | `05_eval_threshold.ipynb` | 测试集评估、ROC/PR、混淆矩阵、阈值-代价、累计增益、置换重要性、时间划分稳健性 |
| 拓展① | `06_seller_risk.ipynb` | 卖家履约风险分层（Wilson 区间 + 漏斗图） |
| 拓展② | `07_delay_regression.ipynb` | 延迟天数回归（MAE / RMSE / R²） |

## 报告与文档

- 课程设计报告（Word）：[reports/课程设计报告书.docx](reports/课程设计报告书.docx)
- 报告通俗解读：[reports/报告通俗解读.md](reports/报告通俗解读.md)
- 术语与方法手册：[docs/术语与方法手册.md](docs/术语与方法手册.md)
- 项目计划书：[docs/项目计划书.md](docs/项目计划书.md)

## 参考文献

1. Olist, Sionek A. Brazilian E-Commerce Public Dataset by Olist[DS/OL]. Kaggle, 2018[2026-12-19]. https://doi.org/10.34740/KAGGLE/DSV/195341.
2. 陈封能, 斯坦巴赫, 卡帕坦, 等. 数据挖掘导论: 原书第2版[M]. 段磊, 张天庆, 等译. 北京: 机械工业出版社, 2019.
3. 周志华. 机器学习[M]. 北京: 清华大学出版社, 2016.
4. Friedman J H. Greedy Function Approximation: A Gradient Boosting Machine[J]. The Annals of Statistics, 2001, 29(5): 1189–1232.
5. Ke G, Meng Q, Finley T, et al. LightGBM: A Highly Efficient Gradient Boosting Decision Tree[C]//Advances in Neural Information Processing Systems (NeurIPS), 2017: 3146–3154.
6. Chawla N V, Bowyer K W, Hall L O, et al. SMOTE: Synthetic Minority Over-sampling Technique[J]. Journal of Artificial Intelligence Research, 2002, 16: 321–357.
7. Lemaître G, Nogueira F, Aridas C K. Imbalanced-learn: A Python Toolbox to Tackle the Curse of Imbalanced Datasets in Machine Learning[J]. Journal of Machine Learning Research, 2017, 18(17): 1–5.
8. He H, Garcia E A. Learning from Imbalanced Data[J]. IEEE Transactions on Knowledge and Data Engineering, 2009, 21(9): 1263–1284.

## 许可证

- 本仓库代码采用 [MIT License](LICENSE)；
- Olist 数据集采用 CC BY-NC-SA 4.0，数据不随仓库分发；使用时请注明数据来源（见上方引用）。
