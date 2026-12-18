# c02_first
import pandas as pd
from review_kit import config, timeline_plot, use_korean_font
from review_kit.report import show
from review_kit.video import (cost_range, light_spans, llm_events,
                              llm_find_events, read_events,
                              review_share, spans_of, truth_table,
                              video_ids)

use_korean_font()  # 그림의 한글이 보이게
# 책의 코드가 만든 합성 창고 영상: 예시 2편·채점 5편(정답은 코드가 앎)
shown, tests = video_ids("예시"), video_ids("채점")
seconds = sum(config.VIDEOS[v]["seconds"] for v in tests)
truths = {name: truth_table(tests, name) for name in config.NEAR_GAPS}
truth = truths[config.NEAR_MAIN]
print(f"채점 영상 {len(tests)}편 · {seconds}초 · 위험 장면 "
      f"{len(truth)}건(정답 {config.NEAR_MAIN})")
# 결과 먼저: 책이 저장한 세 방법의 구간(제미나이는 3회)
runs = range(1, config.VIDEO_LLM_RUNS + 1)
answers = llm_find_events(tests, runs=config.VIDEO_LLM_RUNS)
llm_runs = [llm_events(answers, run) for run in runs]
saved_preds = {"움직임 규칙": [read_events("움직임")],
               "임베딩 찾기": [read_events("임베딩")],
               "제미나이(3회 가운데)": llm_runs}
# 기준선: 사람이 영상 전체를 본다(1시간 = 60,000원, 책의 가정)
rows = [{"방법": "사람이 전부 봄", "찾음/정답": f"{len(truth)}/{len(truth)}",
         "헛경보": "-", "다시 볼 영상(%)": 100.0,
         "1시간당 가정 비용(원)": f"{config.REVIEW_HOUR_COST:,}",
         "정답 A·B 범위(원)": "-"}]
for name, preds in saved_preds.items():
    found = cost_range(preds, truths, seconds)
    main = found["main"]
    rows.append({"방법": name,
                 "찾음/정답": f"{main['found']}/{main['truth']}",
                 "헛경보": main["false"],
                 "다시 볼 영상(%)": review_share(
                     preds[found["run"] - 1], seconds),
                 "1시간당 가정 비용(원)": f"{main['cost']:,}",
                 "정답 A·B 범위(원)": f"{found['low']:,}~"
                                    f"{found['high']:,}"})
show(pd.DataFrame(rows))
# 그림: 채점 영상 하나(t2)의 시간축. 위 두 줄이 정답
one = "t2"
lanes = {f"정답 {name}": spans_of(table, one)
         for name, table in truths.items()}
lanes["움직임 규칙"] = spans_of(saved_preds["움직임 규칙"][0], one)
lanes["임베딩 찾기"] = spans_of(saved_preds["임베딩 찾기"][0], one)
for run, preds in zip(runs, llm_runs):
    lanes[f"제미나이 {run}회"] = spans_of(preds, one)
timeline_plot(lanes, config.VIDEOS[one]["seconds"],
              f"채점 영상 {one}: 정답 구간과 세 방법이 고른 구간",
              light_spans(one))
