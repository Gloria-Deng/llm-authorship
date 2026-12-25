<p align="right">
  <a href="README.md">
    <img src="https://img.shields.io/badge/Language-English-blue?style=for-the-badge" alt="Switch to English">
  </a>
</p>

# 大语言模型来源归因识别（Name That LLM）

**Kaggle Name That LLM（大语言模型作者归因识别挑战赛）** 的独立解决方案。围绕同一提问上下文中多篇回复的文体与作者信号建模，结合四视图稀疏/文体表征、同题文章簇自动对齐及计算预算感知排序机制，以 **Balanced Accuracy** 为官方核心评测指标。

---

## 核心实验与榜单成绩

| 阶段 / 实验方案 | 核心方法说明 | 评测表现 |
|---|---|---|
| **历史最高公开榜成绩（Sub `59029624`）** | 跨模型多视角特征与均衡先验后处理 | **Balanced Accuracy = 0.730** |
| **同题文章配对一致性与队列重排（Sub `59285174`, Dec 3）** | 同题高置信文章对协同作者消歧（5 折全样本均正收益 `+0.00375`） | **0.714**（纯同题配对子管线） |

---

## 原创技术方案

1. **四维风格指纹与问题组去均值中心化（`src/feats.py`、`src/grouping.py`）**：
   - 融合字符级 `2–5 gram`（`rawchar`）、大小写保留词元（`word`）、结构形态脱敏视图（`shapegram`）及 30+ 显式标点/Markdown 排版统计；
   - 利用文本余弦相似层次聚类发现共享提问簇，并在组内执行中心化残差去除主题词汇干扰。
2. **同题文章配对识别与先验冲突重判（`src/ntl_prompt_pairs.py`、`src/ntl_likelihood_queue.py`）**：
   - 基于内容词重叠率与低频共同词统计拟合直方图梯度提升判别器（`PromptPairs`），在高置信识别出的同一题目多篇回复之间利用先验互斥/边界不确定度指标（`ambiguity-cost` / `token-cost`）实施协同重排，留出验证显示每题成对场景下 5 折平衡准确率一致提升 **+0.00375**（稀疏混合场景 **+0.00148 ~ +0.00281**）。
3. **零重型依赖线性矩阵导出推理（`src/export.py`、`src/ktransform.py`、`src/infer.py`）**：
   - 将训练所得高维 TF-IDF 权重导出为纯 `numpy`/`scipy` 稀疏向量核，规避跨推理环境的库版本兼容风险。

---

## 仓库结构

```text
llm-authorship/
├── src/
│   ├── feats.py                 # 四视图文本特征抽取与组内中心化
│   ├── grouping.py              # 层次聚类提问簇自动发现
│   ├── ntl_prompt_pairs.py      # 同题文章识别与跨文章作者冲突消歧分类器
│   ├── ntl_likelihood_queue.py  # 词元预算与边界不确定性感知计算优先级排序器
│   ├── cv.py / pool_cv.py       # 分组留出验证与先验阈值校准
│   └── export.py / ktransform.py / infer.py / kaggle_main.py
├── requirements.txt
└── LICENSE
```

---

## 快速开始

```bash
pip install -r requirements.txt
python src/cv.py --data data
python src/export.py --data data --out artifacts
```
