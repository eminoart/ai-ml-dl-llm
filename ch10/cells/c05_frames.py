# c05_frames
import time
from review_kit import frame_strip
from review_kit.video import read_frames, video_info

# 영상 파일이 스스로 밝힌 값과 실제로 읽은 값을 견준다
info = video_info(paths["t2"])
print(f"t2: {info['fps']:.0f}fps · 알려 준 프레임 "
      f"{info['frames_said']}장 · 실제로 읽은 프레임 "
      f"{info['frames_read']}장 · {info['seconds']:.1f}초 · "
      f"{info['size'][0]}×{info['size'][1]}")
# 프레임 뽑기: 1초에 한 장만 RGB로
start = time.perf_counter()
times, frames = read_frames(paths["t2"], every=1.0)
print(f"1초에 한 장: {len(frames)}장({time.perf_counter() - start:.2f}"
      "초)")
# 2~9초 여덟 장. 9.3초에 떨어진 상자는 9초와 10초 사이로 빠진다
frame_strip(frames[2:10], times[2:10], spans_of(truth, "t2"),
            "1초 간격 프레임(빨간 테두리: 정답 구간 안)")
