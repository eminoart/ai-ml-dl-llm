# 검증 PC(CPU 4코어) 약 1분: 공개 모델(약 450MB) 받기 + 1,000건 예측
from review_kit.config import PUBLIC_MODEL, REVIEW_SHA256
from review_kit.plm import card_check, star_proba

# 점검 절차: 모델 카드에서 학습 데이터·라이선스·나누기 줄을 읽는다
card = card_check(*PUBLIC_MODEL, sha=REVIEW_SHA256)
# 그 모델을 LLM과 같은 1,000건에 돌린다. 별점 1·2 → 불만으로 묶고
# 임곗값은 0.5로 둔다(우리 검증 세트도 그 모델이 봤을 수 있어 고르지
# 않는다)
public_tok, public_model = load_plm(*PUBLIC_MODEL, labels=None)
print("갈래 이름:", public_model.config.id2label)
public_proba = star_proba(public_model, public_tok, test_1000["text"])
public_flag = public_proba >= 0.5
public_1000 = cost_1000(y_1000, public_flag)
rows_1000 = test["row"].isin(test_1000.index).to_numpy()
ft_1000 = cost_1000(y_1000, ft_preds[42][rows_1000])
print(f"같은 {len(test_1000):,}건 1,000건당: 공개 모델 {public_1000:,}원(정확도 "
      f"{(public_flag == y_1000).mean():.3f}, 믿을 수 없는 점수) · "
      f"우리 미세 조정 seed 42 {ft_1000:,}원 · 6장 {base_1000:,}원")
