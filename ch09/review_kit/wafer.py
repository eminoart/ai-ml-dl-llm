"""4장 웨이퍼 맵: 받기·줄이기·캐시, 그리기, 손 특징, 로트 단위 나누기

데이터: MIR-WM811K(Copyright 2015 Jyh-Shing Roger Jang). 조건은 zip 안
Python/readme.txt(저작권 표시 유지, 인용 두 개). 파일은 저장소에 넣지 않고
원 배포처에서 받는다
"""
import gc
import hashlib
import time
import urllib.request
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from scipy import ndimage
from sklearn.base import clone
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

from . import config
from .colab import DRIVE_ROOT, in_colab
from .report import show
from .score import defect_recall

CLASSES = config.WAFER_CLASSES
DEFECTS = list(range(1, len(CLASSES)))  # 결함 8종의 번호 1~8
# 맵 값: 0 웨이퍼 바깥, 1 정상 칩, 2 불량 칩
COLORS = ListedColormap(["white", "#d9d2f7", "#3b2a8c"])
NAMES = ("학습", "검증", "테스트")


def data_folder():
    """받은 zip·풀어 낸 pkl을 둘 폴더(코랩이면 세션 디스크)"""
    folder = Path.cwd() / "data"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def cache_folder():
    """줄인 맵(.npz)을 둘 폴더. 드라이브가 연결돼 있으면 드라이브"""
    drive = DRIVE_ROOT / "MyDrive"
    if in_colab() and drive.exists():
        folder = drive / config.DRIVE_FOLDER / "ch04"
        folder.mkdir(parents=True, exist_ok=True)
        return folder
    return data_folder()


def peak_gb():
    """이 프로세스가 지금까지 쓴 최대 메모리(GB, 리눅스 기준)

    resource 모듈이 없는 OS(Windows)에서는 None
    """
    try:
        import resource
    except ImportError:
        return None
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2


def file_sha256(path):
    """파일 지문(sha256). 받은 파일이 책과 같은 파일인지 견준다"""
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def cache_place(path):
    """캐시가 어디 있는지 사람이 알아볼 이름"""
    if Path(path).resolve().is_relative_to(DRIVE_ROOT):
        return "드라이브"
    if in_colab():
        return "세션 디스크(세션이 끝나면 사라짐)"
    return "이 컴퓨터 폴더"


def copy_with_progress(answer, file, step=10):
    """받으면서 step%마다 한 줄씩 얼마나 받았는지 찍는다"""
    total = int(answer.headers.get("Content-Length") or 0)
    done, shown = 0, 0
    while block := answer.read(1 << 20):
        file.write(block)
        done += len(block)
        if total and done * 100 // total >= shown + step:
            shown = done * 100 // total // step * step
            print(f"  {shown}%({done / 1e6:,.0f}MB)", flush=True)


def download(url, path, timeout=None):
    """url을 path로 받는다. 끊기면 반쯤 받은 파일을 남기지 않는다"""
    timeout = timeout or config.WAFER_TIMEOUT
    part = path.with_name(path.name + ".part")
    try:
        with urllib.request.urlopen(url, timeout=timeout) as answer:
            with open(part, "wb") as file:
                copy_with_progress(answer, file)
    except OSError:
        part.unlink(missing_ok=True)
        raise
    part.rename(path)


def check_sha(path, allow_mismatch=False):
    """지문을 책 값과 견준다. 다르면 멈춘다(pkl을 열지 않는다)

    pickle은 열 때 코드를 실행할 수 있어, 책과 다른 파일은 열지 않는다.
    allow_mismatch=True를 직접 넘겼을 때만 경고하고 이어 간다
    """
    found = file_sha256(path)
    if found == config.WAFER_SHA256:
        print(f"sha256 같음: {found[:12]}…(책이 받은 파일과 같음)")
        return found
    where = (f"sha256 다름: 받은 파일 {found[:12]}…, "
             f"책 {config.WAFER_SHA256[:12]}…")
    if not allow_mismatch:
        raise ValueError(
            f"{where}. pickle은 열 때 코드를 실행할 수 있어 열지 않고 "
            f"멈춥니다. 받다가 깨졌을 수 있으면 {path.name}을 지우고 "
            "다시 실행하세요. 원 배포처가 파일을 바꾼 것을 확인했다면 "
            "load_wafers(allow_mismatch=True)로 실행합니다")
    print(f"경고: {where}. allow_mismatch=True라 이어 감"
          "(숫자가 책과 다를 수 있음)")
    return found


def fetch_pickle(folder, allow_mismatch=False):
    """zip을 받아(이미 있으면 건너뜀) Python/ 폴더만 풀고 pkl 경로"""
    pkl = folder / config.WAFER_PICKLE
    if pkl.exists():
        print("풀어 둔 파일 있음:", pkl.name)
        return pkl
    archive = folder / Path(config.WAFER_URL).name
    if not archive.exists():
        start = time.perf_counter()
        print("받는 중(약 345MB):", config.WAFER_URL)
        download(config.WAFER_URL, archive)
        print(f"받기 {time.perf_counter() - start:.0f}초")
    check_sha(archive, allow_mismatch)
    start = time.perf_counter()
    with zipfile.ZipFile(archive) as zipped:
        members = [name for name in zipped.namelist()
                   if name.startswith(config.WAFER_FOLDER)]
        zipped.extractall(folder, members)
    print(f"풀기(Python/ 폴더만) {time.perf_counter() - start:.0f}초")
    return pkl


def shrink(wafer_map, size):
    """맵을 size×size로 줄인다. 가장 가까운 칸 값을 그대로 쓴다

    값을 섞는(보간) 방법을 쓰면 1.5처럼 '반쯤 불량인 칩'이 생긴다
    """
    height, width = wafer_map.shape
    rows = ((np.arange(size) + 0.5) * height / size).astype(int)
    cols = ((np.arange(size) + 0.5) * width / size).astype(int)
    return wafer_map[np.ix_(rows, cols)]


def map_digest(wafer_map):
    """줄이기 전 맵의 지문(크기·값이 같으면 같은 수)"""
    data = np.ascontiguousarray(wafer_map, dtype=np.uint8)
    head = np.array(data.shape, dtype=np.int64).tobytes()
    code = hashlib.blake2b(head + data.tobytes(), digest_size=8)
    return int.from_bytes(code.digest(), "little", signed=True)


def labeled_table(pkl):
    """pkl을 열어 라벨 있는 행만 남긴다(라벨 없는 행은 값이 배열)"""
    start = time.perf_counter()
    table = pd.read_pickle(pkl)
    print(f"열기 {time.perf_counter() - start:.1f}초, "
          f"전체 {len(table):,}장")
    labeled = table["failureType"].map(lambda v: isinstance(v, str))
    kept = table.loc[labeled].reset_index(drop=True)
    del table  # 원래 표(약 2GB)를 지워 메모리를 돌려준다
    gc.collect()
    return kept


def convert(table, size):
    """라벨 있는 표 → 줄인 맵 배열과 정보 표"""
    maps = np.stack([shrink(m, size) for m in table["waferMap"]])
    info = pd.DataFrame({
        "pattern": table["failureType"].to_numpy(),
        "lotName": table["lotName"].to_numpy(),
        "waferIndex": table["waferIndex"].astype(int).to_numpy(),
        "given": table["trainTestLabel"].to_numpy(),
        "digest": [map_digest(m) for m in table["waferMap"]],
    })
    info["label"] = info["pattern"].map(CLASSES.index)
    return maps.astype(np.uint8), info


def save_cache(path, maps, info):
    columns = {name: info[name].to_numpy() for name in info.columns}
    for name in ("pattern", "lotName", "given"):
        columns[name] = columns[name].astype(str)
    np.savez_compressed(path, maps=maps, **columns)


def read_cache(path):
    with np.load(path) as saved:
        maps = saved["maps"]
        info = pd.DataFrame({name: saved[name] for name in saved.files
                             if name != "maps"})
    return maps, info


def load_wafers(size=None, folder=None, cache=None,
                allow_mismatch=False):
    """웨이퍼 맵을 받아 size×size로 줄인 배열과 정보 표를 돌려준다

    받기 → sha256 대조(다르면 멈춤) → Python/만 풀기 → 열기 →
    라벨 있는 행만 → 줄이기 → 캐시(.npz). 캐시가 있으면 그것만 읽는다
    """
    size = size or config.WAFER_SIZE
    cache = Path(cache or cache_folder())
    path = cache / f"wm811k-{size}.npz"
    start = time.perf_counter()
    if path.exists():
        maps, info = read_cache(path)
        print(f"캐시 읽기 {time.perf_counter() - start:.1f}초"
              f"({cache_place(path)}): {path}")
        return maps, info
    pkl = fetch_pickle(Path(folder or data_folder()), allow_mismatch)
    table = labeled_table(pkl)
    maps, info = convert(table, size)
    del table
    gc.collect()
    save_cache(path, maps, info)
    peak = peak_gb()
    memory = f", 최대 메모리 약 {peak:.1f}GB" if peak else ""
    print(f"받기부터 캐시 저장까지 {time.perf_counter() - start:.0f}초"
          + memory)
    print(f"캐시({cache_place(path)}):", path)
    return maps, info


def count_table(info):
    """패턴마다 장 수와 비율"""
    counts = info["pattern"].value_counts().reindex(CLASSES)
    table = pd.DataFrame({"패턴": CLASSES, "장 수": counts.to_numpy()})
    table["비율(%)"] = (table["장 수"] / len(info) * 100).round(2)
    return table


def draw_wafer(ax, wafer_map, title=""):
    """맵 한 장: 흰색 바깥, 연보라 정상 칩, 남색 불량 칩"""
    ax.imshow(wafer_map, cmap=COLORS, vmin=0, vmax=2,
              interpolation="nearest")
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def wafer_gallery(maps, info, seed=config.SEED):
    """패턴마다 맵 한 장씩(seed로 고정해 고름)"""
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(1, len(CLASSES), figsize=(13, 2.2))
    for ax, name in zip(axes, CLASSES):
        rows = np.flatnonzero(info["pattern"].to_numpy() == name)
        draw_wafer(ax, maps[rng.choice(rows)], name)
    fig.tight_layout()
    plt.show()


def wafer_grid(maps, titles, columns=4, size=2.3):
    """맵 여러 장을 격자로(5장 오류·라벨 의심 갤러리). titles는 맵마다"""
    if len(maps) == 0:
        print("그릴 맵 없음")
        return
    rows = -(-len(maps) // columns)  # 올림 나눗셈
    fig, axes = plt.subplots(rows, columns, squeeze=False,
                             figsize=(columns * size, rows * size * 1.4))
    for ax in axes.ravel():
        ax.axis("off")
    for ax, wafer_map, title in zip(axes.ravel(), maps, titles):
        draw_wafer(ax, wafer_map, title)
    fig.tight_layout()
    plt.show()


# 손으로 만든 특징 10개. 사람이 맵에서 보는 것을 숫자로 바꾼다
RINGS = 5  # 가운데에서 가장자리까지 고리 수
SECTORS = 8  # 각도 구간 수(45도씩)
FEATURES = ["불량 칩 비율",
            *[f"고리{i + 1} 불량 비율" for i in range(RINGS)],
            "각도 최대 비율", "각도 흩어짐",
            "가장 큰 덩어리", "덩어리 길쭉함"]
FEATURE_NOTES = {
    "불량 칩 비율": "웨이퍼 전체가 얼마나 까만가",
    "고리1~5 불량 비율": "가운데(1)부터 가장자리(5)까지 어디에 몰렸나",
    "각도 최대 비율": "45도 구간 중 가장 까만 쪽은 얼마나 까만가",
    "각도 흩어짐": "한쪽으로 몰렸나, 고르게 퍼졌나",
    "가장 큰 덩어리": "붙어 있는 불량 칩 덩어리가 웨이퍼의 몇 %인가",
    "덩어리 길쭉함": "그 덩어리가 긁힌 줄처럼 길쭉한가(0 둥금 ~ 1 선)",
}


def zone_grids(size):
    """칸마다 가운데에서의 거리와 각도 구간 번호"""
    rows, cols = np.indices((size, size)) - (size - 1) / 2
    distance = np.hypot(rows, cols)
    angle = np.arctan2(rows, cols) + np.pi  # 0 ~ 2π
    sector = (angle / (2 * np.pi) * SECTORS).astype(int) % SECTORS
    return distance, sector


def zone_ratios(chips, bad, zones, count):
    """구역(번호 0~count-1)마다 불량 칩 / 칩. 칩이 없으면 0"""
    ratios = []
    for zone in range(count):
        inside = zones == zone
        total = (chips & inside).sum(axis=(1, 2))
        ratios.append((bad & inside).sum(axis=(1, 2))
                      / np.maximum(total, 1))
    return np.stack(ratios, axis=1)


def blob_shape(bad, chips):
    """가장 큰 불량 덩어리의 크기(칩 대비)와 길쭉함"""
    labels, count = ndimage.label(bad, structure=np.ones((3, 3)))
    if count == 0:
        return 0.0, 0.0
    sizes = np.bincount(labels.ravel())[1:]
    biggest = sizes.argmax() + 1
    points = np.argwhere(labels == biggest)
    share = sizes.max() / max(chips, 1)
    if len(points) < 3:
        return share, 0.0
    small, large = np.linalg.eigvalsh(np.cov(points.T))
    return share, 1 - small / large if large > 0 else 0.0


def chunk_features(maps):
    size = maps.shape[1]
    distance, sector = zone_grids(size)
    chips, bad = maps > 0, maps == 2
    reach = np.where(chips, distance, 0).max(axis=(1, 2))
    ring = (distance / np.maximum(reach, 1)[:, None, None]
            * RINGS).astype(int).clip(0, RINGS - 1)
    count = chips.sum(axis=(1, 2))
    sectors = zone_ratios(chips, bad, sector[None], SECTORS)
    blobs = [blob_shape(b, c) for b, c in zip(bad, count)]
    return np.column_stack([
        bad.sum(axis=(1, 2)) / np.maximum(count, 1),
        zone_ratios(chips, bad, ring, RINGS),
        sectors.max(axis=1), sectors.std(axis=1),
        np.array(blobs)])


def wafer_features(maps, chunk=10_000):
    """맵마다 손으로 만든 특징 10개(열 이름은 우리말)"""
    parts = [chunk_features(maps[i:i + chunk])
             for i in range(0, len(maps), chunk)]
    return pd.DataFrame(np.vstack(parts), columns=FEATURES)


def group_split(labels, groups, seed=config.SEED):
    """로트 단위 60/20/20: 같은 로트는 한 세트에만 들어간다

    패턴 비율을 맞추며 로트를 5조각으로 묶고(StratifiedGroupKFold)
    조각 0을 테스트, 1을 검증, 나머지 셋을 학습으로 쓴다
    """
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True,
                                 random_state=seed)
    pieces = [rows for _, rows in folds.split(labels, labels, groups)]
    train = np.sort(np.concatenate(pieces[2:]))
    return train, np.sort(pieces[1]), np.sort(pieces[0])


def random_split(labels, seed=config.SEED):
    """로트를 보지 않고 웨이퍼를 무작위로 60/20/20(패턴 비율은 맞춤)"""
    rows = np.arange(len(labels))
    rest, test = train_test_split(rows, test_size=0.2, random_state=seed,
                                  stratify=labels)
    train, valid = train_test_split(rest, test_size=0.25,
                                    random_state=seed,
                                    stratify=labels[rest])
    return np.sort(train), np.sort(valid), np.sort(test)


def thin_normal(rows, labels, keep, seed=config.SEED):
    """rows 중 정상(0번)만 keep 비율로 덜어 낸다(결함은 모두 남김)"""
    rng = np.random.default_rng(seed)
    normal = rows[labels[rows] == 0]
    kept = rng.choice(normal, round(len(normal) * keep), replace=False)
    return np.sort(np.concatenate([rows[labels[rows] != 0], kept]))


def lot_fold_scores(model, X, labels, groups, seed=config.SEED,
                    keep=None):
    """로트 단위 5조각: 넷으로 배우고 남은 하나로 재기를 다섯 번

    조각마다 결함 8종 평균 재현율(흔들림 범위에 쓴다). keep을 주면
    배우는 네 조각에서만 정상을 그 비율로 덜어 낸다(대표 모델과 같은
    조건). 재는 조각은 자연 비율 그대로 둔다
    """
    X, labels = np.asarray(X), np.asarray(labels)
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True,
                                 random_state=seed)
    scores = []
    for fit_rows, eval_rows in folds.split(X, labels, groups):
        if keep is not None:
            fit_rows = thin_normal(fit_rows, labels, keep, seed)
        part = clone(model).fit(X[fit_rows], labels[fit_rows])
        scores.append(defect_recall(labels[eval_rows],
                                    part.predict(X[eval_rows])))
    return scores


def split_table(info, parts, show_table=True):
    """세트마다 패턴별 장 수와 로트 수"""
    table = pd.DataFrame({"패턴": CLASSES})
    for name, rows in zip(NAMES, parts):
        counts = info["pattern"].iloc[rows].value_counts()
        table[name] = counts.reindex(CLASSES, fill_value=0).to_numpy()
    lots = [info["lotName"].iloc[rows].nunique() for rows in parts]
    if show_table:
        show(table)
        print("장 수:", ", ".join(f"{n} {len(r):,}"
                                for n, r in zip(NAMES, parts)),
              "/ 로트 수:", ", ".join(f"{n} {c:,}"
                                    for n, c in zip(NAMES, lots)))
    return table


def shared_lots(lots, first, second):
    """두 세트에 함께 들어간 로트 수"""
    return len(set(lots[first]) & set(lots[second]))


def shared_maps(digests, train, test):
    """테스트 맵 중 학습 세트에 완전히 같은 맵이 있는 장 수"""
    return int(np.isin(digests[test], digests[train]).sum())
