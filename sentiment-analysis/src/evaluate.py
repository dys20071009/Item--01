import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from datasets import load_dataset
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
from preprocess import clean_text
import pandas as pd

# ===== 1. 加载已保存的模型和向量化器 =====
model = joblib.load('models/best_model.pkl')
vectorizer = joblib.load('models/vectorizer.pkl')

# ===== 2. 加载并清洗测试集 =====
print("加载测试集...")
test_df = pd.DataFrame(load_dataset("stanfordnlp/imdb")['test'])
X_test = vectorizer.transform(test_df['text'].apply(clean_text))
y_test = test_df['label'].values

# ===== 3. 预测 =====
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"最佳模型测试集准确率: {acc:.4f}")
print(classification_report(y_test, y_pred, target_names=['负面', '正面']))

# ===== 4. 绘制混淆矩阵 =====
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(7, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Negative', 'Positive'], yticklabels=['Negative', 'Positive'],
            cbar_kws={'label': 'Count'})
plt.xlabel('Predicted Label', fontsize=12)
plt.ylabel('True Label', fontsize=12)
plt.title(f'Logistic Regression Confusion Matrix (Accuracy {acc:.2%})', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('report/model_comparison.png', dpi=150, bbox_inches='tight')
plt.show()

