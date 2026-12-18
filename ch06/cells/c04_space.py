from review_kit import fit_text_model

# 띄어쓰기 단위: 빈칸으로 자른 말 그대로 단어 빈도 표(TF-IDF)를
# 만들어 로지스틱 회귀로 배운다. C 세 값 중 검증 세트로 고른다
space_model, space_cut, space_tune = fit_text_model(
    train["text"], y_train, valid["text"], y_valid)
space_vec = space_model[0]  # 단어 빈도 표를 만드는 단계
# 틀린 장면: 순서만 바꾼 두 문장(책이 만든 예문)은 같은 줄이 된다
pair = ["가격은 별로인데 맛은 좋아요", "맛은 별로인데 가격은 좋아요"]
pair_rows = space_vec.transform(pair)
print("두 줄에 든 말:", " ".join(
    space_vec.get_feature_names_out()[pair_rows[0].indices]))
print("두 줄이 같은가:", (pair_rows[0] != pair_rows[1]).nnz == 0)
