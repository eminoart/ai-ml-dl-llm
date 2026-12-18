import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

# 숫자 확인: 책이 만든 세 문장으로 TF-IDF를 손으로 계산해 견준다
docs = ["배송 빠름 좋음", "배송 느림", "포장 좋음 좋음"]
vec = TfidfVectorizer(tokenizer=str.split, token_pattern=None)
tool = vec.fit_transform(docs).toarray()
words = vec.get_feature_names_out()
counts = np.array([[d.split().count(w) for w in words] for d in docs])
seen = (counts > 0).sum(axis=0)  # 그 말이 나온 문장 수
# 교과서 꼴: 개수 × log(문장 수 / 나온 문장 수)
book = counts * np.log(len(docs) / seen)
# scikit-learn 기본: log((1 + 문장 수) / (1 + 나온 문장 수)) + 1,
# 그다음 문장마다 길이 1로 맞춘다
mine = counts * (np.log((1 + len(docs)) / (1 + seen)) + 1)
mine = mine / np.linalg.norm(mine, axis=1, keepdims=True)
print("말:", " ".join(words))
for i, doc in enumerate(docs):
    print(f"'{doc}' 교과서 {np.round(book[i], 2)} · 도구 "
          f"{np.round(tool[i], 2)} · 손 계산 {np.round(mine[i], 2)}")
print("도구와 손 계산이 같은가:", np.allclose(tool, mine))
