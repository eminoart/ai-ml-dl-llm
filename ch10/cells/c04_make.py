# c04_make
# 검증 PC 약 15초: 7편(합계 5분 30초)을 만들어 videos/에 쓴다
from review_kit.video import make_video, play_video, same_videos

# 각본(config.VIDEOS)과 seed가 같으면 프레임까지 같은 영상이 나온다
made = pd.DataFrame([make_video(v) for v in config.VIDEOS])
show(made[["id", "role", "seconds", "bytes"]])
same_videos(made)
paths = dict(zip(made["id"], made["path"]))
play_video(paths["t2"])  # 코랩에서는 재생 단추가 보인다
