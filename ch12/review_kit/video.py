"""10장 영상: 합성 창고 영상·프레임 뽑기·장면 찾기 채점·제미나이

영상은 책의 코드가 만든 합성 영상이다(결정 166). 천장에 고정한 카메라가
바닥을 내려다본 장면으로, 가운데 가로 통로를 지게차가 오가고 사람이
통로를 건넌다. 각본(config.VIDEOS)과 seed가 같으면 같은 프레임이 나오고
정답 구간은 영상을 만든 코드가 계산한다. 실제 카메라와 달리 질감·가림·
화질 문제가 없다. 영상 파일은 저장소에 넣지 않는다(만드는 코드만).
제미나이 저장 응답(saved/llm/ch10-video.jsonl) 한 줄의 칸(영상·키 없음):
  id·kind·run  영상 id, "fps1"처럼 보낸 fps, 회차(1부터)
  model·model_version·date·tier  요청 모델, 답한 모델, 실행일, 키 등급
  prompt_sha·video_sha  보낸 글·영상 파일의 SHA-256, fps 보낸 fps
  parsed  {장면: [{시작, 끝, 종류, 이유}]}(형식이 깨지면 null), bad
  tries·seconds·usage  보낸 횟수, 걸린 초, 토큰(영상 토큰 따로)
"""
import datetime
import hashlib
import json
import re
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from .classify import append_cache, cache_path, read_cache, sha
from .compare import against, boot_result
from .compare import overlap as range_overlap
from .llm import find_key, usage_of
from .report import show
from .speech import gemini_client
from .vision import fallback_reason, worth_retry

LANE_Y = 120  # 지게차 통로 가운데(세로 픽셀)
SPAN = (60, 260)  # 지게차가 오가는 가로 범위
FORK_SPEED = 30  # 지게차 속도(픽셀/초)
DWELL = 1.5  # 통로 끝에서 멈추는 초
HALF_LENGTH = config.FORKLIFT_LENGTH // 2  # 지게차 가운데에서 앞·뒤 끝
HALF_WIDTH = 11  # 지게차 가운데에서 옆
WALK_SPEED = 45  # 사람 걸음(픽셀/초)
CROSS_HALF = 2.0  # 건너는 사람이 통로 가운데 앞뒤로 보이는 초
CROSS_GAPS = {"근접": 5, "사이": 50, "멀리": None}  # None: 될 수 있는 한 멀리
LIGHT_SECONDS = {"반사": 3, "그림자": 4, "어두움": 3}
PICKERS = ((40, 12), (200, 9))  # 선반 앞을 오가는 사람(세로 위치, 속도)
CAMERA_SEED = 7  # 바닥·선반 무늬(카메라가 하나라 늘 같음)
NOISE = 2.5  # 카메라 잡음(밝기 표준편차)
VIDEO_LIST = "ch10-videos.csv"  # 책이 만든 영상 목록·지문
EVENTS_FILE = "ch10-events.csv"  # 움직임·임베딩이 찾은 구간(저장본)
EMBED_FILE = "ch10-embed.csv"  # 1초마다 임베딩 닮음 점수(저장본)
CALL_LOG = "ch10-calls.json"  # 10장 호출 수 기록(saved/llm/)
KINDS = ("근접", "물건 떨어짐")


# ---- 합성 영상: 움직임과 정답 ----------------------------------------
def forklift_x(t, phase):
    """초마다 지게차 가운데의 가로 위치와 앞 방향(+1 오른쪽, -1 왼쪽)

    통로 왼쪽 끝과 오른쪽 끝을 같은 속도로 오가고 끝에서 잠시 멈춘다
    """
    leg = (SPAN[1] - SPAN[0]) / FORK_SPEED
    u = (np.asarray(t, dtype=float) + phase) % (2 * (leg + DWELL))
    back = u - leg - DWELL  # 돌아오는 길에서 지난 초
    x = np.select([u < leg, u < leg + DWELL, back < leg],
                  [SPAN[0] + u * FORK_SPEED, SPAN[1],
                   SPAN[1] - back * FORK_SPEED], SPAN[0])
    heading = np.where((back >= 0) & (back < leg), -1, 1)
    return x, heading


def gap_to_forklift(px, py, fx):
    """사람 가운데에서 지게차 사각형(포크 포함)까지 거리(픽셀)"""
    dx = np.maximum(np.abs(px - fx) - HALF_LENGTH, 0)
    dy = np.maximum(np.abs(py - LANE_Y) - HALF_WIDTH, 0)
    return np.hypot(dx, dy)


def crossing_x(tc, phase, want):
    """tc초에 통로를 건널 자리: 지게차와 가장 가까울 때 want 픽셀"""
    window = np.arange(tc - CROSS_HALF, tc + CROSS_HALF + 0.01, 0.1)
    fx, _ = forklift_x(window, phase)
    py = LANE_Y + (window - tc) * WALK_SPEED
    places = np.arange(20, 301, 2)
    nearest = np.array([gap_to_forklift(x, py, fx).min() for x in places])
    if want is None:
        return float(places[nearest.argmax()])
    return float(places[np.abs(nearest - want).argmin()])


def scene(spec):
    """각본 → 프레임마다 지게차·사람 위치, 떨어지는 상자, 조명"""
    t = np.arange(round(spec["seconds"] * config.VIDEO_FPS))
    t = t / config.VIDEO_FPS
    fx, heading = forklift_x(t, spec["phase"])
    people, drops, lights = [], [], []
    rng = np.random.default_rng(spec["seed"])
    for n, (tc, what) in enumerate(spec["script"]):
        if what in CROSS_GAPS:
            xc = crossing_x(tc, spec["phase"], CROSS_GAPS[what])
            side = 1 if n % 2 == 0 else -1  # 위→아래, 아래→위 번갈아
            y = LANE_Y + side * (t - tc) * WALK_SPEED
            seen = np.abs(t - tc) <= CROSS_HALF
            people.append((np.full(len(t), xc), np.where(seen, y, np.nan)))
        elif what == "떨어짐":
            drops.append((tc, float(rng.integers(40, 280))))
        else:
            lights.append((what, tc, LIGHT_SECONDS[what]))
    for y0, speed in PICKERS:  # 선반 앞에서 물건을 고르는 사람
        u = (t * speed + spec["seed"] * 37) % 480
        people.append((40 + np.where(u < 240, u, 480 - u),
                       np.full(len(t), float(y0))))
    return {"t": t, "fx": fx, "heading": heading, "people": people,
            "drops": drops, "lights": lights}


def to_spans(flags, times, step, merge_gap=config.MERGE_GAP):
    """참인 프레임이 이어진 곳 → (시작, 끝) 구간. 짧게 끊긴 곳은 잇는다

    한 프레임은 그 시각부터 step초 동안으로 본다
    """
    spans = []
    for flag, t in zip(flags, times):
        if not flag:
            continue
        if spans and t - spans[-1][1] <= merge_gap + 1e-9:
            spans[-1][1] = t + step
        else:
            spans.append([t, t + step])
    return [(round(a, 1), round(b, 1)) for a, b in spans]


def nearest_gaps(parts):
    """프레임마다 지게차와 가장 가까운 사람까지 거리(없으면 inf)"""
    gaps = np.full(len(parts["t"]), np.inf)
    for px, py in parts["people"]:
        gap = gap_to_forklift(px, py, parts["fx"])
        gaps = np.fmin(gaps, np.where(np.isnan(py), np.inf, gap))
    return gaps


def truth_events(video_id, near_gap=None):
    """정답 구간: 근접(거리 ≤ near_gap픽셀)과 상자가 떨어지는 순간"""
    near_gap = near_gap or config.NEAR_GAPS[config.NEAR_MAIN]
    parts = scene(config.VIDEOS[video_id])
    close = nearest_gaps(parts) <= near_gap
    rows = [(video_id, a, b, "근접") for a, b in
            to_spans(close, parts["t"], 1 / config.VIDEO_FPS)]
    rows += [(video_id, tc, round(tc + config.DROP_SECONDS, 1),
              "물건 떨어짐") for tc, _ in parts["drops"]]
    table = pd.DataFrame(rows, columns=["video", "start", "end", "kind"])
    return table.sort_values("start", ignore_index=True)


def video_ids(role=None):
    """역할(예시·채점)로 고른 영상 id"""
    return [v for v, spec in config.VIDEOS.items()
            if role is None or spec["role"] == role]


def truth_table(ids, gap_name=config.NEAR_MAIN):
    """여러 영상의 정답 구간을 한 표로(gap_name: NEAR_GAPS의 A·B)"""
    near_gap = config.NEAR_GAPS[gap_name]
    return pd.concat([truth_events(v, near_gap) for v in ids],
                     ignore_index=True)


def light_spans(video_id):
    """조명이 바뀌는 구간(빛 반사·그림자·어두워짐)"""
    script = config.VIDEOS[video_id]["script"]
    return [(what, t, t + LIGHT_SECONDS[what]) for t, what in script
            if what in LIGHT_SECONDS]


# ---- 합성 영상: 그리기와 파일 ----------------------------------------
def floor_image(seed):
    """바닥·통로 선·선반(카메라마다 같음)과 선반 위 상자(영상마다)"""
    import cv2

    width, height = config.VIDEO_SIZE
    low = np.random.default_rng(CAMERA_SEED).normal(0, 8, (6, 8))
    floor = 150 + cv2.resize(low.astype(np.float32), (width, height),
                             interpolation=cv2.INTER_CUBIC)
    image = np.repeat(floor[:, :, None], 3, axis=2).astype(np.uint8)
    for top in (0, height - 34):  # 위·아래 선반
        image[top:top + 34] = (70, 60, 50)
        image[top:top + 34, ::64] = (40, 40, 40)
    for y in (LANE_Y - 22, LANE_Y + 22):  # 지게차 통로 노란 선
        cv2.line(image, (0, y), (width, y), (0, 200, 230), 2)
    rng = np.random.default_rng(seed)
    for top in (6, height - 28):  # 선반 위 상자(색·폭이 영상마다 다름)
        x = 6
        while x < width - 20:
            wide = int(rng.integers(12, 22))
            r, g, b = rng.integers(60, 160, 3)
            image[top:top + 22, x:x + wide] = (b * 0.4, g * 0.7, r)
            x += wide + int(rng.integers(3, 10))
    return image


def draw_forklift(image, x, heading):
    """주황 몸통, 어두운 운전석, 앞쪽 검은 포크 두 개"""
    import cv2

    x, y, h = int(round(x)), LANE_Y, int(heading)
    back, front, tip = x - h * HALF_LENGTH, x + h * 8, x + h * HALF_LENGTH
    cv2.rectangle(image, (min(back, front), y - HALF_WIDTH),
                  (max(back, front), y + HALF_WIDTH), (0, 130, 255), -1,
                  cv2.LINE_AA)
    cab = x - h * 10
    cv2.rectangle(image, (min(cab, back), y - 8), (max(cab, back), y + 8),
                  (20, 60, 120), -1, cv2.LINE_AA)
    for side in (-6, 6):
        cv2.rectangle(image, (min(front, tip), y + side - 1),
                      (max(front, tip), y + side + 1), (30, 30, 30), -1)


def draw_person(image, x, y):
    """노란 조끼(원)와 흰 안전모(가운데 점)"""
    import cv2

    center = (int(round(x)), int(round(y)))
    cv2.circle(image, center, 7, (0, 230, 255), -1, cv2.LINE_AA)
    cv2.circle(image, center, 3, (245, 245, 245), -1, cv2.LINE_AA)


def draw_box(image, t, tc, x):
    """선반 상자: tc초부터 DROP_SECONDS 동안 바닥으로 떨어진다"""
    import cv2

    fall = 0.0 if t < tc else min((t - tc) / config.DROP_SECONDS, 1.0)
    corners = cv2.boxPoints(((x, 22 + fall * 34), (12, 12), fall * 35))
    cv2.fillPoly(image, [np.round(corners).astype(np.int32)],
                 (40, 90, 170), cv2.LINE_AA)


def add_light(image, t, lights):
    """빛 반사(밝은 점이 지나감)·그림자(어두운 띠)·전체 어두워짐"""
    height, width = image.shape[:2]
    yy, xx = np.mgrid[0:height, 0:width]
    for kind, t0, seconds in lights:
        if not t0 <= t <= t0 + seconds:
            continue
        done = (t - t0) / seconds
        if kind == "반사":
            cx = -40 + done * (width + 80)
            spot = np.exp(-((xx - cx) ** 2 + (yy - 150) ** 2) / 1800)
            image += 90 * spot[:, :, None]
        elif kind == "그림자":
            cx = -80 + done * (width + 160)
            band = np.exp(-((xx - cx) ** 2) / 5000)
            image *= (1 - 0.45 * band)[:, :, None]
        else:  # 어두움: 0.45초 동안 어두워졌다가 끝에서 돌아온다
            image *= 1 - 0.3 * min(1, done / 0.15, (1 - done) / 0.15)
    return image


def render_frames(spec):
    """각본대로 프레임(BGR, uint8)을 하나씩 만든다"""
    parts = scene(spec)
    floor = floor_image(spec["seed"])
    noise = np.random.default_rng(spec["seed"])
    for i, t in enumerate(parts["t"]):
        image = floor.copy()
        for tc, x in parts["drops"]:
            draw_box(image, t, tc, x)
        draw_forklift(image, parts["fx"][i], parts["heading"][i])
        for px, py in parts["people"]:
            if not np.isnan(py[i]):
                draw_person(image, px[i], py[i])
        image = add_light(image.astype(np.float32), t, parts["lights"])
        image += noise.normal(0, NOISE, image.shape).astype(np.float32)
        yield np.clip(image, 0, 255).astype(np.uint8)


def video_folder():
    return Path.cwd() / "videos"


def make_video(video_id, folder=None):
    """영상 한 편을 mp4로 쓰고 지문 두 개(프레임·파일)를 돌려준다

    프레임 지문은 코덱과 상관없이 같은 각본이면 같다. 파일 지문은 OpenCV
    판이 같아야 같다(제미나이에 보낸 파일과 같은지 볼 때 쓴다)
    """
    import cv2

    folder = Path(folder or video_folder())
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{video_id}.mp4"
    code = cv2.VideoWriter_fourcc(*config.VIDEO_CODEC)
    writer = cv2.VideoWriter(str(path), code, config.VIDEO_FPS,
                             config.VIDEO_SIZE)
    if not writer.isOpened():  # 코덱이 없으면 빈 파일만 생긴다
        raise RuntimeError(f"코덱 {config.VIDEO_CODEC}로 영상을 쓸 수 "
                           "없음(OpenCV 판 확인)")
    frames = hashlib.sha256()
    for image in render_frames(config.VIDEOS[video_id]):
        frames.update(image.tobytes())
        writer.write(image)
    writer.release()
    data = path.read_bytes()
    return {"id": video_id, "role": config.VIDEOS[video_id]["role"],
            "seconds": config.VIDEOS[video_id]["seconds"],
            "frames_sha": frames.hexdigest(),
            "file_sha": hashlib.sha256(data).hexdigest(),
            "bytes": len(data), "path": str(path)}


def read_video_list():
    """책이 만든 영상 목록(id·역할·초·지문). 영상 파일은 없다"""
    return pd.read_csv(config.SAVED_DIR / VIDEO_LIST)


def same_videos(made):
    """방금 만든 영상이 책의 영상과 같은지(프레임·파일 지문)"""
    book = read_video_list().set_index("id")
    made = made.set_index("id")
    frames = (made["frames_sha"] == book.loc[made.index, "frames_sha"])
    files = (made["file_sha"] == book.loc[made.index, "file_sha"])
    print(f"책과 같은 프레임: {frames.sum()}/{len(made)}편 · 같은 mp4 "
          f"파일: {files.sum()}/{len(made)}편(OpenCV 판이 다르면 "
          "파일만 다를 수 있음)")
    return bool(frames.all())


def play_video(path):
    """노트북에서 재생 단추를 보여 준다

    OpenCV가 쓴 mp4(MPEG-4 코덱)는 브라우저가 못 틀어서, ffmpeg가 있으면
    H.264로 바꾼 사본을 보여 준다(코랩에는 ffmpeg가 있다)
    """
    if shutil.which("ffmpeg") is None:
        print("(ffmpeg가 없어 재생 단추는 건너뜀)")
        return
    path = Path(path)
    out = path.with_name(f"{path.stem}-h264.mp4")
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(path),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(out)],
                   check=True)
    try:
        from IPython.display import Video, display
    except ImportError:
        print("(재생 단추는 노트북에서 보임)")
        return
    display(Video(str(out), embed=True, width=480))


# ---- 프레임 뽑기 ------------------------------------------------------
def open_video(path):
    """영상 파일을 열고 (capture, fps). 못 열면 바로 알린다"""
    import cv2

    capture = cv2.VideoCapture(str(path))
    fps = capture.get(cv2.CAP_PROP_FPS)
    if not capture.isOpened() or fps <= 0:
        capture.release()
        raise RuntimeError(f"영상을 열 수 없음: {path}")
    return capture, fps


def video_info(path):
    """OpenCV가 알려 준 fps·프레임 수와 실제로 읽은 프레임 수"""
    import cv2

    capture, fps = open_video(path)
    said = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    size = (int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    read = 0
    while capture.grab():  # 그림으로 풀지 않고 세기만
        read += 1
    capture.release()
    return {"fps": fps, "frames_said": said, "frames_read": read,
            "seconds": read / fps, "size": size}


def iter_frames(path, every=None):
    """(초, 프레임 BGR)을 차례로. every초마다 한 장(None이면 모두)

    건너뛸 프레임은 grab()으로 넘기기만 하고 남길 것만 그림으로 푼다
    """
    capture, fps = open_video(path)
    skip = 1 if every is None else max(1, round(every * fps))
    index = 0
    try:  # 중간에 멈춰도 파일을 닫는다
        while capture.grab():
            if index % skip == 0:
                ok, image = capture.retrieve()
                if not ok:
                    break
                yield round(index / fps, 2), image
            index += 1
    finally:
        capture.release()


def read_frames(path, every=1.0):
    """every초마다 한 장씩 뽑은 시각 배열과 RGB 프레임 목록"""
    import cv2

    times, frames = [], []
    for t, image in iter_frames(path, every):
        times.append(t)
        frames.append(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    return np.array(times), frames


# ---- 전통 방식: 움직임 규칙 ------------------------------------------
def motion_series(path, noise, every=None):
    """프레임마다 바로 앞 프레임과의 밝기 차이 평균(움직임 양)

    흑백으로 바꾸고 가로 MOTION_WIDTH 픽셀로 줄인 뒤 잰다. 차이가
    noise 이하인 화소는 잡음으로 보고 0으로 둔다. every=1.0
    이면 1초 간격 프레임끼리 견준다(첫 프레임은 0)
    """
    import cv2

    width = config.MOTION_WIDTH
    height = width * config.VIDEO_SIZE[1] // config.VIDEO_SIZE[0]
    rows, before = [], None
    for t, image in iter_frames(path, every):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, (width, height),
                           interpolation=cv2.INTER_AREA)
        moved = 0.0
        if before is not None:
            diff = cv2.absdiff(small, before)
            moved = np.where(diff > noise, diff, 0).mean()
        rows.append((t, float(moved)))
        before = small
    return pd.DataFrame(rows, columns=["t", "score"])


def to_events(series, cut, step, shortest=0.0):
    """점수가 cut을 넘는 프레임들 → 구간 목록(한 프레임 = step초)

    짧게 끊긴 곳을 이은 뒤 shortest초보다 짧은 구간은 버린다
    """
    flags = series["score"].to_numpy() > cut
    spans = to_spans(flags, series["t"].to_numpy(), step)
    return [(a, b) for a, b in spans if b - a >= shortest - 1e-9]


def events_table(series_by_video, cut, step, shortest=0.0):
    """영상마다 점수 → 한 표(video·start·end)"""
    rows = [(v, a, b) for v, series in series_by_video.items()
            for a, b in to_events(series, cut, step, shortest)]
    return pd.DataFrame(rows, columns=["video", "start", "end"])


def pick_cut(series_by_video, truth, step, seconds, count=200,
             shortest=0.0):
    """예시 영상에서 영상 1시간당 가정 비용이 가장 낮은 임곗값

    후보는 점수의 분위수 count개. 비용이 같으면 더 높은(덜 올리는) 값
    """
    scores = np.concatenate([s["score"] for s in series_by_video.values()])
    cuts = np.unique(np.quantile(scores, np.linspace(0, 1, count)))
    rows = []
    for cut in cuts:
        found = score_events(
            events_table(series_by_video, cut, step, shortest), truth,
            seconds)
        rows.append({"cut": cut, "cost": found["cost"],
                     "found": found["found"], "false": found["false"]})
    table = pd.DataFrame(rows)
    best = table[table["cost"] == table["cost"].min()].iloc[-1]
    return float(best["cut"]), table


def pick_noise(paths, truth, seconds, shortest=0.0):
    """잡음 문턱 후보마다 임곗값을 고르고, 예시 영상 비용이 가장 낮은 문턱

    paths는 예시 영상만 넘긴다. 비용이 같으면 작은 문턱(덜 거르는 값)
    """
    step = 1 / config.VIDEO_FPS
    rows = []
    for noise in config.MOTION_NOISES:
        series = {v: motion_series(p, noise) for v, p in paths.items()}
        cut, table = pick_cut(series, truth, step, seconds,
                              shortest=shortest)
        rows.append({"noise": noise, "cut": cut,
                     "cost": int(table["cost"].min())})
    table = pd.DataFrame(rows)
    best = table[table["cost"] == table["cost"].min()].iloc[0]
    return int(best["noise"]), table


# ---- 딥러닝: 사전학습 이미지 모델 임베딩으로 닮은 장면 찾기 ----------
def load_frame_net(device=None):
    """4장과 같은 ResNet-18(ImageNet). 마지막 층을 빼 512칸 벡터"""
    from .cnn import load_resnet

    return load_resnet(device)


def frame_embeddings(frames, net, batch=32):
    """RGB 프레임마다 512칸 벡터(길이 1로 맞춤)

    짧은 변을 224픽셀로 줄이고 ImageNet 평균·표준편차로 맞춘다
    """
    import torch
    from torch.nn import functional

    from .cnn import IMAGENET_MEAN, IMAGENET_STD

    device = next(net.parameters()).device
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    parts = []
    with torch.no_grad():
        for start in range(0, len(frames), batch):
            chunk = np.stack(frames[start:start + batch])
            x = torch.from_numpy(chunk).permute(0, 3, 1, 2).float() / 255
            x = functional.interpolate(x, scale_factor=224 / x.shape[2],
                                       mode="bilinear", antialias=True)
            x = (x - mean) / std
            parts.append(net(x.to(device)).cpu().numpy())
    vectors = np.vstack(parts)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def similarity(vectors, examples):
    """프레임마다 예시 프레임들과의 코사인 유사도 중 가장 큰 값"""
    return (vectors @ examples.T).max(axis=1)


def in_spans(times, spans):
    """시각마다 구간 안인가(참거짓 배열)"""
    times = np.asarray(times)
    inside = np.zeros(len(times), dtype=bool)
    for a, b in spans:
        inside |= (times >= a) & (times < b)
    return inside


def danger_frames(vectors, times, truth, inside=True):
    """정답 구간 안에 든 1초 프레임의 벡터(예시 장면)

    inside=False면 구간 밖 프레임(안전 장면, 고쳐 보기 c17에서 씀)
    """
    spans = list(zip(truth["start"], truth["end"]))
    return vectors[in_spans(times, spans) == inside]


def embed_scores(paths, truth, net=None):
    """영상마다 1초 프레임의 닮음 점수(예시 장면과의 유사도 최댓값)

    예시 장면은 예시 영상의 정답 구간 프레임. 채점 영상은 예시 영상
    전부와, 예시 영상은 다른 예시 영상과 견준다(임곗값 고르기용).
    leak 열은 틀린 장면: 채점 영상 자기 안의 정답 구간 프레임과 견줌.
    safe 열은 예시 영상의 안전 장면(정답 구간 밖)과의 유사도 최댓값.
    took 열은 그 영상 프레임 한 장을 뽑고 벡터로 바꾸는 데 든 초
    """
    net = net or load_frame_net()
    vectors, times, took = {}, {}, {}
    for v, path in paths.items():
        start = time.perf_counter()
        times[v], frames = read_frames(path, config.EMBED_EVERY)
        vectors[v] = frame_embeddings(frames, net)
        took[v] = (time.perf_counter() - start) / len(frames)
    danger, safe = {}, {}
    for v in paths:
        part = truth[truth["video"] == v]
        danger[v] = danger_frames(vectors[v], times[v], part)
        safe[v] = danger_frames(vectors[v], times[v], part, inside=False)
    shown = video_ids("예시")
    columns = {"video": [], "t": [], "score": [], "safe": [], "leak": [],
               "took": []}
    for v in paths:
        others = np.vstack([danger[e] for e in shown if e != v])
        calm = np.vstack([safe[e] for e in shown if e != v])
        own = config.VIDEOS[v]["role"] == "채점" and len(danger[v])
        count = len(times[v])
        columns["video"] += [v] * count
        columns["t"] += list(times[v])
        columns["score"] += list(similarity(vectors[v], others))
        columns["safe"] += list(similarity(vectors[v], calm))
        columns["leak"] += (list(similarity(vectors[v], danger[v]))
                            if own else [np.nan] * count)
        columns["took"] += [took[v]] * count
    return pd.DataFrame(columns)


def by_video(table, ids, column="score"):
    """긴 표 → {영상 id: (t, score) 표}. column 값을 score로 읽는다"""
    return {v: table.loc[table["video"] == v, ["t", column]]
            .rename(columns={column: "score"}) for v in ids}


def saved_path(name):
    return config.SAVED_DIR / name


def keep_events(method, table):
    """찾은 구간을 저장본과 견주고, 저장본이 없으면 쓴다"""
    path = saved_path(EVENTS_FILE)
    old = pd.read_csv(path) if path.exists() else None
    if old is not None and (old["method"] == method).any():
        book = old[old["method"] == method].drop(columns="method")
        same = len(book.merge(table.round(1),
                              on=["video", "start", "end"]))
        print(f"{method}: 책의 저장 결과와 같은 구간 {same}/{len(book)}개"
              f"(지금 찾은 구간 {len(table)}개)")
        return
    rows = table[["video", "start", "end"]].assign(method=method)
    new = rows if old is None else pd.concat([old, rows])
    new.round(1).to_csv(path, index=False)
    print("저장:", path)


def read_events(method):
    """책이 저장한 구간(움직임 규칙·임베딩 찾기)"""
    table = pd.read_csv(saved_path(EVENTS_FILE))
    return table[table["method"] == method].drop(columns="method")


def keep_scores(table):
    """닮음 점수 저장(저장본이 있으면 덮어쓰지 않고 견준다)"""
    path = saved_path(EMBED_FILE)
    if path.exists():
        old = pd.read_csv(path)
        close = np.isclose(old["score"], table["score"], atol=1e-3)
        print(f"책의 저장 점수와 같은 프레임: {close.sum()}/{len(old)}장"
              "(소수 셋째 자리까지)")
        return
    table.round(5).to_csv(path, index=False)
    print("저장:", path)


def read_scores():
    """책이 저장한 1초 프레임 닮음 점수(took은 저장 당시 초)"""
    print("임베딩 대신 책이 저장한 점수를 읽었습니다(시간은 저장 당시 값)")
    return pd.read_csv(saved_path(EMBED_FILE))


# ---- 채점: 사건 단위 구간 일치 ---------------------------------------
def overlap(a, b):
    """두 구간이 겹친 초(겹치지 않으면 0)"""
    return max(0.0, min(a[1], b[1]) - max(a[0], b[0]))


def same_kind(pred, truth):
    """종류가 같은가. 종류를 내지 않는 방법(움직임·임베딩)은 늘 참"""
    if len(pred) < 3 or len(truth) < 3 or pd.isna(pred[2]):
        return True
    return pred[2] == truth[2]


def is_hit(pred, truth, tol=config.MATCH_TOL):
    """종류가 같고, 1초 이상 겹치거나 시작 시각이 tol초 안이면 찾음

    구간은 (시작, 끝) 또는 (시작, 끝, 종류)
    """
    return same_kind(pred, truth) and (
        overlap(pred, truth) >= config.MATCH_OVERLAP
        or abs(pred[0] - truth[0]) <= tol)


def match_events(preds, truths, tol=config.MATCH_TOL):
    """한 영상의 예측 구간과 정답 구간 짝짓기(하나는 하나와만)

    더 많이 겹친 짝부터(같으면 시작 차이가 작은 짝부터) 정한다. 돌려주는
    것: 짝 [(예측 번호, 정답 번호)], 놓친 정답 번호, 헛경보 예측 번호
    """
    pairs = sorted(
        ((overlap(p, g), -abs(p[0] - g[0]), i, j)
         for i, p in enumerate(preds) for j, g in enumerate(truths)
         if is_hit(p, g, tol)), reverse=True)
    used_pred, used_truth, matched = set(), set(), []
    for *_, i, j in pairs:
        if i not in used_pred and j not in used_truth:
            used_pred.add(i)
            used_truth.add(j)
            matched.append((i, j))
    missed = [j for j in range(len(truths)) if j not in used_truth]
    false = [i for i in range(len(preds)) if i not in used_pred]
    return matched, missed, false


def event_cost(missed, review_seconds, seconds):
    """영상 1시간당 가정 비용(원, 결정 E37)

    = 다시 볼 영상 비율 × 사람이 영상 1시간을 보는 값 + 놓침 × 단가
    (놓침은 1시간 환산). 헛경보는 건수가 아니라 다시 볼 시간으로 든다
    """
    hours = seconds / 3600
    review = review_seconds / 3600 * config.REVIEW_HOUR_COST
    return round((review + missed * config.MISS_COST) / hours)


def spans_of(table, video):
    part = table[table["video"] == video]
    return list(zip(part["start"], part["end"]))


def kind_spans(table, video):
    """(시작, 끝, 종류) 목록. 종류 열이 없으면 종류는 None"""
    part = table[table["video"] == video]
    kinds = part["kind"] if "kind" in part else [None] * len(part)
    return list(zip(part["start"], part["end"], kinds))


def padded(spans, length, pad=config.REVIEW_PAD):
    """구간을 앞뒤로 pad초 넓히고(영상 안으로 자름) 겹친 곳을 합친다"""
    merged = []
    for start, stop in sorted(spans):
        start, stop = max(0.0, start - pad), min(length, stop + pad)
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], stop)
        else:
            merged.append([start, stop])
    return [(a, b) for a, b in merged]


def review_by_video(preds, pad=config.REVIEW_PAD):
    """영상마다 사람이 다시 볼 구간(알림 앞뒤 pad초 포함, 결정 E41)"""
    return {v: padded(spans_of(preds, v), config.VIDEOS[v]["seconds"],
                      pad) for v in preds["video"].unique()}


def review_spans(preds, pad=config.REVIEW_PAD):
    """사람이 다시 볼 구간 길이(초) 목록: 겹친 곳은 한 번만"""
    return [round(b - a, 3) for spans in review_by_video(preds, pad)
            .values() for a, b in spans]


def review_share(preds, seconds):
    """사람이 다시 볼 영상 비율(%)"""
    return round(100 * sum(review_spans(preds)) / seconds, 1)


def inside(span, spans):
    """span이 spans 가운데 한 구간 안에 통째로 드는가"""
    return any(a <= span[0] + 1e-9 and span[1] <= b + 1e-9
               for a, b in spans)


def score_events(preds, truth, seconds, tol=config.MATCH_TOL):
    """여러 영상의 예측 표를 정답 표로 채점한다

    seconds는 채점한 영상 길이의 합. hit는 정답 행마다 짝을 지었는가,
    seen은 짝은 없지만 사람이 다시 볼 구간 안에 통째로 들었는가(결정
    168, 놓침 비용 없음), caught는 둘 중 하나(부트스트랩이 쓴다).
    shifts는 찾은 짝의 시작 차이(초), review는 다시 볼 구간 길이 목록,
    false는 헛경보 건수(참고용)
    """
    preds = preds[preds["video"].isin(truth["video"])]
    hit = pd.Series(False, index=truth.index)
    false, shifts = 0, []
    for video in truth["video"].unique():
        rows = truth.index[truth["video"] == video]
        guesses = kind_spans(preds, video)
        matched, _, extra = match_events(guesses, kind_spans(truth, video),
                                         tol)
        for i, j in matched:
            hit[rows[j]] = True
            shifts.append(guesses[i][0] - truth.loc[rows[j], "start"])
        false += len(extra)
    spans = review_by_video(preds)
    seen = pd.Series([
        not hit[i] and inside((row.start, row.end), spans.get(row.video, []))
        for i, row in truth.iterrows()], index=truth.index)
    caught = hit | seen
    missed = int((~caught).sum())
    review = [round(b - a, 3) for part in spans.values() for a, b in part]
    return {"found": int(hit.sum()), "truth": len(truth),
            "seen": int(seen.sum()), "missed": missed, "false": false,
            "hit": hit, "caught": caught, "shifts": shifts,
            "review": review,
            "video_review": {v: sum(b - a for a, b in part)
                             for v, part in spans.items()},
            "cost": event_cost(missed, sum(review), seconds)}


def found_text(found, seconds):
    """채점 결과 한 줄: 찾음·헛경보·다시 볼 영상·1시간당 비용"""
    share = 100 * sum(found["review"]) / seconds
    return (f"찾음 {found['found']}/{found['truth']} · 다시 볼 구간에 든 "
            f"놓침 {found['seen']} · 헛경보 {found['false']} · 다시 볼 "
            f"영상 {share:.1f}% · 1시간당 {found['cost']:,}원")


def watch_all(truth, ids):
    """기준선: 사람이 영상 전체를 본다(놓침 0, 다시 볼 영상 100%)"""
    review = [config.VIDEOS[v]["seconds"] for v in ids]
    seconds = sum(review)
    every = pd.Series(True, index=truth.index)
    return {"found": len(truth), "truth": len(truth), "seen": 0,
            "missed": 0, "false": 0, "hit": every, "caught": every,
            "shifts": [], "review": review, "fixed": True,
            "video_review": dict(zip(ids, review)),
            "cost": event_cost(0, seconds, seconds)}


def resample_sum(values, n, rng):
    """values를 제 개수만큼 복원 추출해 더한 값 n개(비면 0)"""
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return np.zeros(n)
    picks = rng.integers(0, len(values), size=(n, len(values)))
    return values[picks].sum(axis=1)


def bootstrap_events(a, b, seconds, n=5000, seed=42):
    """두 방법의 1시간당 비용 차이(a-b)를 단위별로 다시 뽑아 잰다

    층을 나눠 뽑는다(결정 E42): 정답 사건은 두 방법의 놓침 차이를
    짝지어, 다시 볼 구간은 방법마다 제 개수만큼 따로. 기준선(fixed)의
    다시 볼 시간은 고정값이라 뽑지 않는다. 95% 구간(결정 145)
    """
    per_second = config.REVIEW_HOUR_COST / 3600  # 다시 보는 1초 값
    miss_a = np.where(a["caught"], 0, config.MISS_COST)
    miss_b = np.where(b["caught"], 0, config.MISS_COST)
    rng = np.random.default_rng(seed)
    total = resample_sum(miss_a - miss_b, n, rng)
    units = {"사건": len(miss_a)}
    for name, side, sign in (("a", a, 1), ("b", b, -1)):
        review = np.array(side["review"]) * per_second
        if side.get("fixed"):
            total += sign * review.sum()
        else:
            total += sign * resample_sum(review, n, rng)
            units[f"{name} 구간"] = len(review)
    diffs = total / (seconds / 3600)
    low, high = np.percentile(diffs, [2.5, 97.5])
    return {"low": int(round(low)), "high": int(round(high)),
            "a_cheaper": round(float(np.mean(diffs < 0)), 3),
            "n": n, "seed": seed, "units": sum(units.values()),
            "strata": units}


def bootstrap_videos(a, b, truth, n=5000, seed=42):
    """참고: 영상 한 편을 단위로 묶어 다시 뽑은 차이(a-b) 95% 구간

    같은 영상의 사건은 조명·seed를 함께 써서 묶여 있다. 영상이 적으면
    (5편) 거친 값이라 판정에는 쓰지 않고 참고 줄로만 보인다
    """
    per_second = config.REVIEW_HOUR_COST / 3600
    ids = list(truth["video"].unique())
    miss = np.where(a["caught"], 0, config.MISS_COST) - np.where(
        b["caught"], 0, config.MISS_COST)
    per_video = np.array([
        miss[(truth["video"] == v).to_numpy()].sum()
        + (a["video_review"].get(v, 0) - b["video_review"].get(v, 0))
        * per_second for v in ids])
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(ids), size=(n, len(ids)))
    hours = sum(config.VIDEOS[v]["seconds"] for v in ids) / 3600
    diffs = per_video[picks].sum(axis=1) / hours
    low, high = np.percentile(diffs, [2.5, 97.5])
    return {"low": int(round(low)), "high": int(round(high)),
            "n": n, "seed": seed, "units": len(ids)}


def cost_range(runs, truths, seconds, tol=config.MATCH_TOL):
    """예측 표 여러 벌(회차) × 정답 여러 벌(A·B)의 비용 범위

    main은 정답 A로 채점한 회차 중 비용이 가운데인 회차(run은 1부터)
    """
    first = [score_events(p, truths[config.NEAR_MAIN], seconds, tol)
             for p in runs]
    order = sorted(range(len(runs)), key=lambda i: first[i]["cost"])
    middle = order[len(runs) // 2]
    costs = [score_events(p, t, seconds, tol)["cost"]
             for p in runs for t in truths.values()]
    return {"main": first[middle], "run": middle + 1,
            "low": min(costs), "high": max(costs)}


def judge_video(row, base, boot):
    """판정(결정 118·145): 두 범위가 겹치면 흔들림 안, 겹치지 않아도
    층을 나눈 부트스트랩 95% 구간이 0을 품으면 흔들림 안"""
    check = {"method": row["name"], "kind": row["kind"],
             "short": row.get("short", row["name"]),
             "low": int(row["low"]), "high": int(row["high"]),
             "overlap": int(range_overlap(row, base)),
             "overlap_result": against(row, base),
             "rule": "정답 두 문턱 범위 겹침 + 층을 나눈 부트스트랩",
             "bootstrap": boot}
    check["result"] = boot_result(check["overlap_result"], boot)
    return check


def false_alarms(preds, truth, tol=config.MATCH_TOL):
    """예측 표에서 어느 정답과도 짝을 못 지은 행(헛경보)"""
    keep = []
    for video in preds["video"].unique():
        rows = preds.index[preds["video"] == video]
        _, _, extra = match_events(kind_spans(preds, video),
                                   kind_spans(truth, video), tol)
        keep += [rows[i] for i in extra]
    return preds.loc[keep]


COST_HOUR = "영상 1시간당 가정 비용(원)"
VIDEO_COLUMNS = ["방법", COST_HOUR, "흔들림 범위(원)", "찾음/정답",
                 "헛경보", "다시 볼 영상(%)", "영상 1분당 처리 시간",
                 "돈(1분당 / 한 달)", "설명 가능성", "판정",
                 "사람이 전부 볼 때 대비"]


def video_table(rows):
    """5부 비교표(방법마다 한 줄)를 만들어 출력한다"""
    table = pd.DataFrame([{
        "방법": r["name"], COST_HOUR: f"{r['cost']:,}",
        "흔들림 범위(원)": ("-" if r.get("low") is None
                       else f"{r['low']:,}~{r['high']:,}"),
        "찾음/정답": r["found"], "헛경보": r["false"],
        "다시 볼 영상(%)": r.get("share", "-"),
        "영상 1분당 처리 시간": r.get("time", "-"),
        "돈(1분당 / 한 달)": r.get("fee", "-"),
        "설명 가능성": r.get("explain", "-"),
        "판정": r.get("verdict", "-"),
        "사람이 전부 볼 때 대비": r.get("vs_all", "-")} for r in rows],
        columns=VIDEO_COLUMNS)
    show(table)
    return table


def agreement(table_a, table_b, tol=config.MATCH_TOL):
    """정답 두 벌이 얼마나 맞나: b를 정답으로 a를 채점한 찾음·헛경보"""
    seconds = 3600  # 비용은 쓰지 않는다
    found = score_events(table_a, table_b, seconds, tol)
    return {"same": found["found"], "a": len(table_a),
            "b": len(table_b),
            "only_b": found["truth"] - found["found"],
            "only_a": found["false"], "shifts": found["shifts"]}


# ---- LLM: 제미나이 영상 입력 -----------------------------------------
VIDEO_HEAD = (
    "물류창고 천장에 고정한 카메라가 바닥을 위에서 내려다본 영상입니다. "
    "가운데 노란 선 사이가 지게차 통로이고, 주황색 사각형(앞쪽에 검은 "
    "포크 두 개)이 지게차, 가운데 흰 점이 있는 노란 원이 작업자입니다. "
    "다음 위험 장면이 나온 구간을 모두 찾으세요.\n"
    "1) 근접: 지게차와 작업자 사이가 지게차 한 대 길이보다 가까워진 구간\n"
    "2) 물건 떨어짐: 선반의 상자가 바닥으로 떨어지는 순간\n"
    "시각은 영상 처음부터 MM:SS로 적고, 확실하지 않은 장면은 적지 마세요.")
VIDEO_SCHEMA = {
    "type": "object",
    "properties": {"장면": {"type": "array", "items": {
        "type": "object",
        "properties": {"시작": {"type": "string"},
                       "끝": {"type": "string"},
                       "종류": {"type": "string", "enum": list(KINDS)},
                       "이유": {"type": "string"}},
        "required": ["시작", "끝", "종류", "이유"]}}},
    "required": ["장면"],
}
# fps를 높이면 '00:09.200'처럼 소수점이 붙어 온다(사전 확인)
TIME_TEXT = re.compile(r"(\d{1,2}):(\d{2})(\.\d+)?")


class VideoCallLimitError(RuntimeError):
    """10장 호출 상한에 닿음"""


def to_seconds(text):
    """'01:15' → 75.0, '00:09.200' → 9.2. 형식이 다르면 None"""
    found = TIME_TEXT.fullmatch(str(text).strip())
    if found is None or int(found.group(2)) >= 60:
        return None
    minutes, seconds, part = found.groups()
    return int(minutes) * 60 + int(seconds) + float(part or 0)


def parse_scenes(text):
    """응답 글 → 장면 목록. JSON이 깨지면 None(채점에서는 0개)

    종류가 다른 장면은 뺀다. 시각은 여기서 거르지 않고 그대로 남겨
    채점할 때 readable()이 따로 센다
    """
    try:
        answer = json.loads(text or "")
    except json.JSONDecodeError:
        return None
    scenes = answer.get("장면") if isinstance(answer, dict) else None
    if not isinstance(scenes, list):
        return None
    keep = []
    for item in scenes:
        if not isinstance(item, dict) or item.get("종류") not in KINDS:
            continue
        keep.append({k: item.get(k) for k in ("시작", "끝", "종류", "이유")})
    return keep


def readable(scenes):
    """장면 목록 → (시각을 읽은 장면, 시각을 못 읽어 뺀 장면 수)"""
    keep = [item for item in scenes
            if None not in (to_seconds(item.get("시작")),
                            to_seconds(item.get("끝")))]
    return keep, len(scenes) - len(keep)


def call_video(key, data, fps):
    """영상(mp4 바이트)과 정의 글을 보내 JSON {장면}을 한 번 받는다"""
    from google.genai import types

    setup = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_json_schema=VIDEO_SCHEMA)
    clip = types.Part(
        inline_data=types.Blob(data=data, mime_type="video/mp4"),
        video_metadata=types.VideoMetadata(fps=fps))
    return gemini_client(key).models.generate_content(
        model=config.GEMINI_MODEL, contents=[clip, VIDEO_HEAD],
        config=setup)


def video_usage(response):
    """토큰 수와 그중 영상 토큰(입력)"""
    usage = usage_of(response)
    if usage is None:
        return None
    usage = {name: value or 0 for name, value in usage.items()}
    details = response.usage_metadata.prompt_tokens_details or []
    usage["video_tokens"] = sum(
        d.token_count or 0 for d in details
        if getattr(d.modality, "value", d.modality) == "VIDEO")
    return usage


def live_video(key, data, ids):
    """실제로 영상 한 편을 묻고 저장 응답 한 줄로 만든다"""
    video_id, kind, run = ids
    fps = float(kind.removeprefix("fps"))
    start = time.perf_counter()
    response = call_video(key, data, fps)
    record = {"id": video_id, "kind": kind, "run": run,
              "model": config.GEMINI_MODEL,
              "model_version": response.model_version,
              "date": datetime.date.today().isoformat(),
              "tier": config.KEY_TIER or "unknown",
              "prompt_sha": sha(VIDEO_HEAD),
              "video_sha": hashlib.sha256(data).hexdigest(), "fps": fps,
              "parsed": None, "tries": 1,
              "seconds": round(time.perf_counter() - start, 3),
              "usage": video_usage(response)}
    scenes = parse_scenes(response.text)
    if scenes is None:  # 깨진 답은 앞부분만 남긴다
        record["bad"] = (response.text or "")[:60]
    else:
        record["parsed"] = {"장면": scenes}
    return record


def calls_path():
    return config.SAVED_DIR / "llm" / CALL_LOG


def video_calls_used():
    """10장에서 지금까지 보낸 횟수(사전 확인 포함, 실패한 요청도 센다)"""
    path = calls_path()
    if not path.exists():
        return config.VIDEO_CALLS_BEFORE
    return json.loads(path.read_text(encoding="utf-8"))["used"]


def count_video_call():
    """보내기 직전에 한 번 센다. 상한에 닿았으면 보내지 않고 멈춘다"""
    used = video_calls_used()
    if used >= config.VIDEO_CALL_LIMIT:
        raise VideoCallLimitError(
            f"호출 상한 {config.VIDEO_CALL_LIMIT}번에 닿음(지금까지 "
            f"{used}번): 멈추고 저자에게 알림")
    path = calls_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"limit": config.VIDEO_CALL_LIMIT,
              "before": config.VIDEO_CALLS_BEFORE, "used": used + 1}
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")


def save_video_call(send, waits=3, pause=60):
    """저장 응답을 만들 때: 한도 초과·서버 오류면 쉬고 다시 보낸다"""
    import httpx
    from google.genai import errors

    for wait in range(waits):
        count_video_call()
        try:
            return send()
        except (errors.APIError, httpx.TimeoutException) as error:
            if not worth_retry(error) or wait == waits - 1:
                raise
            print(f"{type(error).__name__}: {pause}초 쉬고 다시 보냄")
            time.sleep(pause)


def answer_row(item, video_id, run, source):
    """저장 응답 한 줄 → 결과 표 한 줄(깨진 답은 장면 0개)"""
    parsed = item.get("parsed") or {}
    usage = item.get("usage") or {}
    scenes, unreadable = readable(parsed.get("장면", []))
    return {"video": video_id, "run": run, "source": source,
            "scenes": scenes, "ok": bool(parsed),
            "unreadable": unreadable,
            "input_tokens": usage.get("input_tokens") or 0,
            "video_tokens": usage.get("video_tokens") or 0,
            "output_tokens": (usage.get("output_tokens") or 0)
            + (usage.get("thoughts_tokens") or 0),
            "seconds": item.get("seconds", 0.0),
            "video_sha": item.get("video_sha")}


def llm_find_events(ids, cache="ch10-video", runs=1, fps=1, live=0,
                    save=False, video=None):
    """영상마다 제미나이가 찾은 장면을 표로 돌려준다

    키가 없으면 저장 응답만 읽는다(영상 파일이 없어도 됨). 키가 있고
    live>0이면 1회차 앞 live편만 실제로 묻는다(저장하지 않음). save=True
    면 저장 응답에 없는 것만 물어 파일에 더한다(저자이 만들 때만).
    실제로 물을 때는 video(id → mp4 경로)가 필요하다
    """
    import httpx
    from google.genai import errors

    saved, kind = read_cache(cache), f"fps{fps:g}"
    key = find_key() if (live or save) else None
    if not saved and not key:
        raise FileNotFoundError(f"저장 응답 파일 없음: {cache_path(cache)}")
    rows, called = [], 0
    for run in range(1, runs + 1):
        for i, video_id in enumerate(ids):
            id_run = (video_id, kind, run)
            item, source = saved.get(id_run), "저장"
            if key and not save and run == 1 and i < live:
                data = Path(video(video_id)).read_bytes()
                try:
                    item = live_video(key, data, id_run)
                    source, called = "실제", called + 1
                except (errors.APIError, httpx.TimeoutException) as error:
                    # 한도 초과(429)·서버 오류면 멈추지 않고 저장 응답으로
                    if not worth_retry(error):
                        raise
                    print(f"{fallback_reason(error)}로 남은 건은 "
                          "저장 응답 사용")
                    key = None
            elif item is None and key and save:
                data = Path(video(video_id)).read_bytes()
                item = save_video_call(
                    lambda: live_video(key, data, id_run))
                append_cache(cache, item)
                saved[id_run] = item
                source, called = "실제", called + 1
            if item is None:
                raise FileNotFoundError(
                    f"저장 응답 없음: {cache_path(cache).name} "
                    f"{video_id} {kind} {run}회")
            if item["prompt_sha"] != sha(VIDEO_HEAD):
                print(f"주의: 보낸 글이 저장 응답과 다름({video_id})")
            rows.append(answer_row(item, video_id, run, source))
    table = pd.DataFrame(rows)
    print(source_line(table, saved, called, kind))
    return table


def source_line(table, saved, called, kind):
    """결과 출처 한 줄: 실제 호출 수, 저장 응답 실행일·모델, 형식 깨짐,
    시각을 못 읽어 뺀 장면 수(형식이 바뀌면 찾음만 조용히 줄어든다)"""
    stored = int((table["source"] == "저장").sum())
    dates = sorted({item["date"] for item in saved.values()})
    when = f"{dates[0]}~{dates[-1]}" if len(dates) > 1 else "".join(dates)
    line = f"{kind}: 실제 호출 {called}건 · 저장 응답 {stored}건"
    if stored:
        line += f"({when}, {config.GEMINI_MODEL})"
    return (line + f" · 형식 깨짐 {int((~table['ok']).sum())}건 · 시각을 "
            f"못 읽은 장면 {int(table['unreadable'].sum())}개")


def llm_events(answers, run):
    """한 회차의 장면 → 구간 표(1초보다 짧은 구간은 1초로 늘린다)"""
    rows = []
    part = answers[answers["run"] == run]
    for video_id, scenes in zip(part["video"], part["scenes"]):
        for item in scenes:
            start = to_seconds(item["시작"])
            end = max(to_seconds(item["끝"]), start + 1)
            rows.append((video_id, start, end, item["종류"], item["이유"]))
    return pd.DataFrame(rows, columns=["video", "start", "end", "kind",
                                       "reason"])


# ---- 비용 -------------------------------------------------------------
def month_minutes():
    """한 달 영상(분): 카메라 × 하루 시간 × 30일(책의 가정)"""
    return config.CAMERAS * config.CAMERA_HOURS * 60 * config.MONTH_DAYS


def per_minute(seconds, video_seconds):
    """영상 1분을 처리한 초"""
    return float(np.sum(seconds) / (np.sum(video_seconds) / 60))
