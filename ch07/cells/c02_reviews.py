import pandas as pd
from review_kit import (config, drop_duplicates, load_reviews,
                        split_reviews, use_korean_font)
from review_kit.sample import same_split

use_korean_font()  # 그림의 한글이 보이게

# 6장과 같은 리뷰를 같은 seed로 나눈다(6장에서 받았으면 읽기만)
clean = drop_duplicates(load_reviews())
train, valid, test = split_reviews(clean)
# 6장이 저장한 테스트 예측(행 번호·정답·예측·불만 확률). 나누기가
# 6장과 다르면 여기서 멈춘다
saved6 = pd.read_csv(config.SAVED_DIR / "ch06-test-preds.csv.gz")
preds6 = same_split(test, saved6)
y_test = test["label"].to_numpy()
y_by_row = clean.set_index("row")["label"]  # 행 번호 → 정답
