# 검증 PC(CPU 4코어) 약 5분: 모델 받기 + 녹음 5,900개 임베딩.
# USE_SAVED = True면 몇 초(책이 저장한 확률을 읽음, 시간은 저장 당시
# 값). 이 장에서 USE_SAVED는 이 한 곳에만 있다
import time
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from review_kit import seconds_text
from review_kit.audio import (embed_clips, fit_run, fold_costs,
                              keep_run, load_audio_model,
                              load_audio_run, one_by_one, run_choice)
from review_kit.plm import count_params

USE_SAVED = False
if USE_SAVED:
    w2v_run = load_audio_run("w2v")
    print("저장본을 읽었습니다(시간은 저장 당시 값): saved/ch08-runs/w2v")
else:
    # 처음엔 모델 파일을 받는다. HF_TOKEN이 없다는 경고는 그대로 둔다.
    # LOAD REPORT 표는 UNEXPECTED가 quantizer.·project_로 시작하면
    # 정상(사전학습 때만 쓰던 부분). MISSING이 있으면 이름·커밋 확인
    extractor, w2v = load_audio_model(*config.AUDIO_MODEL)
    train_rows = (samples["split"] == "학습").to_numpy()
    start = time.perf_counter()
    embeds = embed_clips(clips[train_rows], extractor, w2v)
    embed_seconds = time.perf_counter() - start
    rest = embed_clips(clips[~train_rows], extractor, w2v)
    table_768 = pd.DataFrame(index=list(ids[train_rows])
                             + list(ids[~train_rows]),
                             data=np.vstack([embeds, rest]))
    print(f"숫자(가중치) {count_params(w2v):,}개 · 임베딩 표 "
          f"{table_768.shape} · 학습 녹음 {train_rows.sum():,}개 "
          f"{embed_seconds:.0f}초")
    # 모델 본체는 고치지 않고 마지막 분류기(로지스틱)만 배운다
    w2v_run = fit_run("wav2vec2-base 임베딩 + 로지스틱", make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=2000)), table_768,
        samples, {"model": "/".join(config.AUDIO_MODEL),
                  "embed_seconds": round(embed_seconds, 1),
                  "params": count_params(w2v), "device": "CPU"})
    w2v_run.fit_seconds += embed_seconds  # 학습 = 임베딩 + 분류기
    head = w2v_run.model
    w2v_run.one_seconds = one_by_one(lambda y: head.predict_proba(
        embed_clips(y[None], extractor, w2v)), clips[test_rows])
    keep_run(w2v_run, "w2v")
w2v_pick = run_choice(w2v_run, labels)
w2v_folds = fold_costs(w2v_run, labels, w2v_pick["cut"])
print(f"임곗값 {w2v_pick['cut']:.2f} · 테스트 1,000건당 "
      f"{w2v_pick['cost']:,}원(화자 5조각 {min(w2v_folds):,}~"
      f"{max(w2v_folds):,}원) · 넘김 {w2v_pick['넘김']:.1%} · 잘못 "
      f"{w2v_pick['잘못']:.1%}")
print(f"학습 {seconds_text(w2v_run.fit_seconds)} · 1건 응답 "
      f"{w2v_run.one_seconds:.3f}초({w2v_run.settings['device']})")
