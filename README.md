# 大语言模型来源归因识别（Name That LLM）

**Kaggle Name That LLM（大语言模型作者归因识别挑战赛）** 的独立解决方案。任务是根据单段生成文本及其所属问题上下文，在多个主流闭源与开源大语言模型家族之间准确辨别文本来源，采用 **Balanced Accuracy** 作为核心评测指标。

---

## 核心成绩与方法特点

- **公开榜成绩**：Balanced Accuracy **0.730**（提交编号 `59029624`）。
- **无重型 GPU 推理依赖**：自主构建高精度字符-词-句法形体多视图线性判别与组中心化管道（`ktransform.py`、`feats.py`、`infer.py`），在 Kaggle 提交环境中无需加载数十亿参数大模型权重即可实现高效精准推断。

---

## 原创技术方案

1. **四维风格指纹与形态掩码（`src/feats.py`）**：
   - **字符 N-gram 视图（`rawchar`, 2–5 gram）**：捕捉标点偏好、Markdown 排版标记、Unicode 引号习惯等微弱生成器指纹；
   - **区分大小写词级视图（`word`, 1–2 gram）**：捕获特定模型偏好的固定衔接短语（如列表过渡词与学术高频词）；
   - **结构形状脱敏视图（`shapegram`）**：将实词映射为大小写形状模式（如 `Xxxx`）与数字占位，专注捕捉纯句法节律而不受具体主题词汇干扰；
   - **显式风格统计矩阵**：句长方差、段首列表比例、冒号/破折号密度、代码块与加粗语法频率等 30+ 手工文体特征。
2. **问题提示词聚类与组内去均值中心化（`src/grouping.py`、`src/feats.py`）**：
   - 由于不同题干会系统性改变语言风格，利用层次聚类自动划分文本共享问题簇，并在每个问题簇内部对 TF-IDF 表达与风格向量执行 `centre_by_groups` 去均值残差化，逼迫模型只依赖“模型独有写作习惯”而非题面语义作答。
3. **无外部重库依赖线性/逻辑回归推理导出（`src/export.py`、`src/ktransform.py`、`src/infer.py`）**：
   - 离线拟合完成全部稀疏矩阵（`LinearSVC` / `LogisticRegression`）权重后导出轻量参数，Kaggle 在线推理仅依赖 `numpy`、`scipy`、`pandas` 和纯矩阵运算完成预测，规避环境版本冲突。
4. **先验校准交叉验证框架（`src/cv.py`、`src/pool_cv.py`）**：
   - 针对测试集类别先验平衡特性，在交叉验证中引入每类温度/截距先验优化，精准对齐本地指标与竞赛 Balanced Accuracy 走势。

---

## 仓库结构

```text
llm-authorship/
├── src/
│   ├── feats.py         # 多视图文本清洗、shapegram 与文体特征抽取、组中心化
│   ├── grouping.py      # 文本余弦相似层次聚类与问题簇自动发现
│   ├── cv.py            # 按问题组留出交叉验证及类别均衡阈值寻优
│   ├── pool_cv.py       # 扩展无重叠外部语料辅助训练对比实验
│   ├── export.py        # 无 scikit-learn 推理依赖的参数化模型导出器
│   ├── ktransform.py    # 轻量纯 NumPy/SciPy 稀疏文本矩阵推理核
│   ├── infer.py         # 本地测试预测脚本
│   └── kaggle_main.py   # Kaggle 提交环境无外部库推理入口
├── requirements.txt
└── LICENSE
```

---

## 快速开始

```bash
pip install -r requirements.txt

# 1. 运行多视图本地交叉验证
python src/cv.py --data data

# 2. 训练完整成员并导出轻量级部署参数
python src/export.py --data data --out artifacts

# 3. 执行依赖精简推理生成提交 CSV
python src/infer.py --artifacts artifacts --test data/test.csv --out outputs/submission.csv
```
