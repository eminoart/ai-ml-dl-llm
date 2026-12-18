# 검증 PC 약 20초: 녹음 5,900개 읽기 + MFCC 계산
import time
import numpy as np
from review_kit.audio import (clip_frames, load_clip, load_clips,
                              loudness, mel_image, mfcc_table,
                              picture_data, quiet_cut,
                              read_pictures)

ids = samples["id"]
start = time.perf_counter()
clips = load_clips(folder, ids)  # 1초보다 짧으면 뒤를 0으로 채움
short = int((clip_frames(folder, ids) < config.SAMPLE_RATE).sum())
print(f"녹음 {len(clips):,}개 읽기 {time.perf_counter() - start:.0f}초"
      f" · 1초보다 짧아 0으로 채운 녹음 {short:,}개")
# 소리를 그림으로: c02의 첫 그림을 녹음에서 직접 계산해 본다
yes = load_clip(folder, config.PICTURE_CLIPS[0])
print("숫자", yes.shape, "→ 멜 스펙트로그램", mel_image(yes).shape)
again = picture_data(yes, config.PICTURE_CLIPS[0], "yes")
print("c02의 그림 재료와 같은가:", again == read_pictures()[0])
# MFCC: 멜 스펙트로그램을 녹음마다 숫자 80개로 줄인 요약
start = time.perf_counter()
features = mfcc_table(clips, ids)
mfcc_seconds = time.perf_counter() - start
print(f"MFCC 표 {features.shape} · {mfcc_seconds:.0f}초")
# 지름길 점검: 소리 크기 하나로 무음을 가르면(문턱은 학습 세트로)
level = loudness(clips)
quiet = (samples["label"] == "무음").to_numpy()
fit = (samples["split"] == "학습").to_numpy()
cut = quiet_cut(level[fit], quiet[fit])
said = level < cut
test_rows = (samples["split"] == "테스트").to_numpy()
print(f"소리 크기로 무음 가르기(테스트): 무음 {quiet[test_rows].sum()}개"
      f" 중 {int((said & quiet)[test_rows].sum())}개, 말소리 "
      f"{int((~quiet)[test_rows].sum())}개 중 "
      f"{int((said & ~quiet)[test_rows].sum())}개를 무음이라 함")
