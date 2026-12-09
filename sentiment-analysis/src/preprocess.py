import re
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# 使用 sklearn 内置英文停用词（无需下载）
stop_words = ENGLISH_STOP_WORDS

def clean_text(text: str) -> str:
    """清洗单条影评文本"""
    # 1. 去除HTML标签（IMDB数据常有<br />）
    text = re.sub(r'<[^>]+>', ' ', text)
    # 2. 保留字母，转小写
    text = re.sub(r'[^a-zA-Z]', ' ', text).lower()
    # 3. 分词 + 去停用词
    tokens = text.split()
    tokens = [w for w in tokens if w not in stop_words and len(w) > 2]
    return ' '.join(tokens)
