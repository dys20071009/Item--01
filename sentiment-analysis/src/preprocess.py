import re
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# 使用 sklearn 内置英文停用词
stop_words = ENGLISH_STOP_WORDS

def clean_text(text: str) -> str:
    # 清洗单条影评文本
    text = re.sub(r'<[^>]+>', ' ', text)
    text = re.sub(r'[^a-zA-Z]', ' ', text).lower()
    tokens = text.split()
    tokens = [w for w in tokens if w not in stop_words and len(w) > 2]
    return ' '.join(tokens)
