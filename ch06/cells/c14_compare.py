import datetime
from kiwipiepy import __version__ as kiwi_version
from review_kit import (MISSED_COMPLAINT, REVIEW_COST, save_compare,
                        save_preds, seconds_text, stage_plot,
                        stage_table)

# 6장 비교표: 단계마다 테스트 세트 값 + 흔들림 범위(5조각)
explain = {"단어 목록(부분 문자열)": "걸린 단어 그대로",
           "단어 목록(형태소 일치)": "걸린 단어 그대로",
           "띄어쓰기 단위": "단어별 기여(계수)",
           "형태소 단위": "단어별 기여(형태소 조각)"}
tunes = {"띄어쓰기 단위": space_tune, "형태소 단위": morph_tune}
# 기준선 두 줄: 하나도 안 올림, 모두 올림(배우지 않는 두 끝)
rows = []
for label, flag in (("전부 불만 아님", 0), ("전부 불만", 1)):
    pred = np.full(len(y_test), flag)
    found = flag_scores(y_test, pred)
    rows.append({"name": f"기준선({label})", "kind": "기준선",
                 "cost_1000": cost_1000(y_test, pred), "low": None,
                 "recall": found["재현율"],
                 "precision": found["정밀도"], "time": "-",
                 "explain": "-"})
for name, pred in preds.items():
    found = flag_scores(y_test, pred)
    learn = 0.0  # 단어 목록은 배우지 않는다
    if name in tunes:  # 고른 C의 학습 시간
        tune = tunes[name]
        learn = tune.loc[tune[COST].idxmin(), "학습 시간(초)"]
    label = name if name.startswith("단어") else (
        f"{name} TF-IDF + 로지스틱")
    rows.append({"name": label, "kind": "전통 ML", "short": name,
                 "cost_1000": cost_1000(y_test, pred),
                 "low": min(spread[name]), "high": max(spread[name]),
                 "recall": found["재현율"],
                 "precision": found["정밀도"],
                 "time": seconds_text(learn + seconds[name]) + "(CPU)",
                 "explain": explain[name]})
rows += [{"name": "딥러닝", "cost_1000": None},
         {"name": "LLM", "cost_1000": None}]
compare = stage_table(rows)
print(f"n={len(y_test):,}(테스트 세트, 불만 {int(y_test.sum()):,}건) · "
      f"범위: 학습+검증 5조각 · kiwipiepy {kiwi_version} · "
      f"실행 {datetime.date.today().isoformat()}")
print(f"가정(출처 없는 책의 가정): 잘못 올린 리뷰 {REVIEW_COST:,}원, "
      f"놓친 불만 {MISSED_COMPLAINT:,}원 · 불만 비율 50%는 배포처가 "
      "맞춘 값")
print(f"형태소 분석·캐시 저장 {morph_seconds:.1f}초(c07, 한 번만. "
      "캐시가 있으면 읽는 시간) · 표의 시간 칸에는 넣지 않음")
# 막대: 기준선(전부 불만 아님)은 너무 커서 빼고 표에만 둔다
stage_plot(compare, "3부 중간 비교: 불만 리뷰 고르기(테스트 세트)",
           skip="기준선(전부 불만 아님)")
save_compare(compare, "ch06-compare")
# 7장이 쓸 테스트 예측(행 번호·정답·예측·확률, 리뷰 글은 넣지 않음)
saved = pd.DataFrame({"row": test["row"].to_numpy(), "label": y_test,
                      "suspect": np.isin(np.arange(len(y_test)),
                                         suspects).astype(int)})
for key, name in (("lexicon", "단어 목록(형태소 일치)"),
                  ("space", "띄어쓰기 단위"), ("morph", "형태소 단위")):
    saved[key] = preds[name].astype(int)
saved["morph_proba"] = proba.round(4)
save_preds(saved, "ch06-test-preds")
