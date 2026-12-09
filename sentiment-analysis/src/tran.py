import pandas as pd
import numpy as np
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
from preprocess import clean_text

# ===== 1. 加载数据 =====
dataset = load_dataset("stanfordnlp/imdb")
train_df = pd.DataFrame(dataset['train'])
test_df = pd.DataFrame(dataset['test'])

print(f"训练集: {len(train_df)}, 测试集: {len(test_df)}")

# ===== 2. 清洗 =====
print("清洗训练集文本...")
train_df['clean_text'] = train_df['text'].apply(clean_text)
print("清洗测试集文本...")
test_df['clean_text'] = test_df['text'].apply(clean_text)

# ===== 3. TF-IDF 特征工程 =====
vectorizer = TfidfVectorizer(
    max_features=10000,      # 限制特征维度，防止过拟合
    ngram_range=(1, 2),      # 使用unigram+bigram
    min_df=5,                # 忽略出现少于5次的词
    sublinear_tf=True        # 对数化TF，提升效果
)

X_train = vectorizer.fit_transform(train_df['clean_text'])
X_test = vectorizer.transform(test_df['clean_text'])
y_train = train_df['label'].values
y_test = test_df['label'].values

# ===== 4. 三模型训练与对比 =====
models = {
    '朴素贝叶斯': MultinomialNB(alpha=0.5),
    '逻辑回归': LogisticRegression(C=1.0, max_iter=1000, solver='liblinear'),
    '随机森林': RandomForestClassifier(n_estimators=200, max_depth=50, n_jobs=-1, random_state=42)
}

results = {}
for name, model in models.items():
    print(f"\n{'='*50}")
    print(f"训练模型: {name}")
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    results[name] = {
        'model': model,
        'accuracy': acc,
        'report': classification_report(y_test, y_pred, target_names=['负面', '正面'])
    }
    print(f"测试集准确率: {acc:.4f}")
    print(classification_report(y_test, y_pred, target_names=['负面', '正面']))

# ===== 5. 保存最佳模型 =====
best_name = max(results, key=lambda k: results[k]['accuracy'])
best_model = results[best_name]['model']
print(f"\n最佳模型: {best_name} (准确率: {results[best_name]['accuracy']:.4f})")

joblib.dump(best_model, 'models/best_model.pkl')
joblib.dump(vectorizer, 'models/vectorizer.pkl')
