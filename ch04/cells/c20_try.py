from review_kit import group_split, random_split

# 앞 절 셀(c09·c16)이 만든 이름을 쓴다. 없으면 안내하고 멈춘다
if not all(name in globals() for name in ("clone", "preds")):
    raise RuntimeError("고쳐 보기는 c09·c16 셀까지 먼저 실행하세요")

# 고쳐 보기: 나누는 방식을 바꿔 손 특징 모델만 다시 잰다
SPLIT = "random"  # "lot"로 두면 앞 절(로트 단위)과 같은 숫자
if SPLIT == "random":
    new_train, _, new_test = random_split(y)
else:
    new_train, _, new_test = group_split(y, lots)
new_train = thin_normal(new_train, y, NORMAL_KEEP)
model = clone(hand).fit(feats.iloc[new_train], y[new_train])
new_pred = model.predict(feats.iloc[new_test])
print(f"SPLIT={SPLIT!r}: 학습·테스트 양쪽에 든 로트 "
      f"{shared_lots(lots, new_train, new_test):,}개")
# 패턴마다 재현율: 로트 단위(앞 절 테스트) 대 지금 나눔
table = class_recall(y_test, {"로트 단위": preds["손 특징"]},
                     show=False)
table[SPLIT] = class_recall(y[new_test], {SPLIT: new_pred},
                            show=False)[SPLIT]
table["차이"] = table[SPLIT] - table["로트 단위"]
print(table.drop(columns="장 수").round(3).to_string(index=False))
