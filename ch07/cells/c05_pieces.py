import numpy as np
from review_kit import config
from review_kit.plm import count_params, load_plm, piece_counts
from review_kit.sample import sample_reviews

# KoELECTRA-small v3를 커밋 해시로 불러온다(처음엔 약 57MB를 받음).
# LOAD REPORT 표는 MISSING이 classifier.(새로 붙인 분류 머리),
# UNEXPECTED가 discriminator_predictions.(쓰지 않는 사전학습 머리)로
# 시작하면 정상. electra.로 시작하는 MISSING이 있으면 이름·커밋 확인
tok, model = load_plm(*config.SMALL_MODEL)
print(f"숫자(가중치) {count_params(model):,}개 · 조각 나누개 "
      f"{type(tok).__name__}")
# 책이 만든 예문을 조각(서브워드)으로 나눠 본다. ##은 앞에 붙는 조각
for sample in ("배송은 빨라서 좋았어요", "가격은 별로인데 맛은 좋아요"):
    print(sample, "→", " ".join(tok.tokenize(sample)))
# 테스트 리뷰마다 조각 수(앞뒤 특수 조각 포함). 128을 넘으면 잘린다
counts = piece_counts(test["text"], tok)
print(f"조각 수: 중앙값 {np.median(counts):.0f} · 99% "
      f"{np.percentile(counts, 99):.0f} · 최대 {counts.max()} · "
      f"128 넘음 {int((counts > 128).sum())}건")
# 미세 조정에 쓸 표본(층화, seed 42): 학습 2만 건, 검증 5,000건.
# c06(틀린 장면)을 건너뛰어도 c07·c13이 쓸 수 있게 여기서 만든다
ft_train = sample_reviews(train, config.FT_ROWS)
ft_valid = sample_reviews(valid, config.FT_VALID_ROWS)
y_fv = ft_valid["label"].to_numpy()
