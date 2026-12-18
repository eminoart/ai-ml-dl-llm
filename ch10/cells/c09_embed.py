# c09_embed
# 검증 PC(CPU 4코어) 약 10초. 처음엔 ResNet-18 가중치 약 45MB를 받는다
from review_kit.video import (by_video, embed_scores, keep_scores,
                              read_scores)

USE_SAVED = False  # True: 임베딩 대신 책이 저장한 닮음 점수를 읽는다

if USE_SAVED:
    scores = read_scores()
else:
    # 1초에 한 장 → 512칸 벡터 → 예시 장면과 가장 닮은 정도
    scores = embed_scores(paths, truth_table(list(config.VIDEOS)))
    keep_scores(scores)
# 임곗값: 예시 영상끼리 견준 점수에서(채점 영상은 보지 않는다)
cut_e, _ = pick_cut(by_video(scores, shown), truth_shown, 1.0,
                    shown_seconds)
embed_pred = events_table(by_video(scores, tests), cut_e, 1.0)
embed_found = score_events(embed_pred, truth, seconds)
print(f"임곗값 {cut_e:.4f}(예시 영상) → 채점 영상: "
      f"{found_text(embed_found, seconds)}")
keep_events("임베딩", embed_pred)
