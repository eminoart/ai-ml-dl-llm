from review_kit.audio import holdout_score, random_resplit

# 틀린 장면: 공식 목록을 버리고 학습·테스트 녹음을 무작위로 섞으면?
# 갈래마다 개수는 같게, 화자는 보지 않고 나눈다(무음은 그대로)
mixed = random_resplit(samples)
tests = mixed.loc[mixed["split"] == "테스트", "speaker"]
mixed_speech = tests[~tests.str.contains("-")]  # 무음 조각은 화자 없음
both = mixed_speech.isin(mixed.loc[mixed["split"] == "학습", "speaker"])
print(f"무작위로 섞은 나누기: 테스트 화자 {mixed_speech.nunique()}명 중 "
      f"{mixed_speech[both].nunique()}명이 학습에도 있음")
model = candidates[best]
leak = {"공식 목록(화자 나눔)": holdout_score(
            model, features, samples[samples["split"] != "검증"], labels,
            mfcc_pick["cut"]),
        "무작위로 섞음": holdout_score(model, features, mixed, labels,
                                  mfcc_pick["cut"])}
for name, score in leak.items():
    print(f"{name}: 1,000건당 {score['cost']:,}원 · 정확도 "
          f"{score['accuracy']:.3f}")
