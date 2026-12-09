#  影评情感分类系统

基于传统机器学习的 IMDB 影评情感二分类系统，横向对比三种经典模型，最佳模型测试集准确率达 **88.70%**。

![Python](https://img.shields.io/badge/Python-3.12-blue) ![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-orange) ![Accuracy](https://img.shields.io/badge/Accuracy-88.70%25-brightgreen)

## 模型表现

| 模型 | 测试集准确率 | F1 (正/负) |
|---|---|---|
| 朴素贝叶斯 | 85.04% | 0.85 / 0.85 |
| **逻辑回归** ⭐ | **88.70%** | **0.89 / 0.89** |
| 随机森林 | 84.76% | 0.85 / 0.85 |

混淆矩阵（逻辑回归）：

| | 预测负面 | 预测正面 |
|---|---|---|
| 真实负面 | 11,017 | 1,483 |
| 真实正面 | 1,343 | 11,157 |

![混淆矩阵](report/model_comparison.png)

## 快速开始

### 环境要求
- Python 3.10+

### 安装依赖

```bash
pip install -r requirements.txt
```

### 运行操作
```bash
python src/tran.py
```

### 生成评估图表
```bash
python src/evaluate.py
```
## 项目结构
```
sentiment-analysis/
├── models/               # 训练好的模型
│   ├── best_model.pkl
│   └── vectorizer.pkl
├── report/
│   ├── 实验报告.md
│   └── model_comparison.png
├── src/
│   ├── preprocess.py     # 文本清洗
│   ├── tran.py           # 训练入口
│   └── evaluate.py       # 评估可视化
├── README.md
└── requirements.txt
```
## 核心技术
- **文本清洗**：去除HTML、停用词过滤（sklearn内置词表）
- **特征工程**：TF-IDF + bigram (捕捉“not good”等否定搭配)
- **模型对比**：朴素贝叶斯 VS 逻辑回归 VS 随机森灵：统一特征公平对比
- **关键结论**：逻辑回归在在高维稀疏文本特征上表现最优