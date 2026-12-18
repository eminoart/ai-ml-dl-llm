"""8장 소리: 받기·나누기·무음 조각, 그림·MFCC, 거절 임곗값, 세 방법

데이터: Speech Commands v0.02(Warden 2018, CC BY 4.0). 녹음 파일은
저장소에 넣지 않고 배포처에서 받는다. 책이 바꾼 점: 1초보다 짧은
녹음은 뒤를 0으로 채우고, 배경 잡음 파일에서 1초 조각(무음)을 자르고,
일부 녹음만 골라 쓴다. 9장도 읽기·그림·LLM 오디오 호출을 이어 쓴다
"""
import datetime
import functools
import hashlib
import io
import json
import time
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import StratifiedGroupKFold

from . import config
from .classify import append_cache, cache_path, read_cache, sha
from .llm import find_key, usage_of
from .vision import worth_retry
from .wafer import copy_with_progress, file_sha256

LABELS = config.ARS_LABELS
SPEECH = ("yes", "no")  # 바로 처리할 수 있는 답
HANDOVER = "넘김"  # 상담원에게 넘김
NOISE_DIR = "_background_noise_"
SPLITS = ("학습", "검증", "테스트")


# ---- 받기·풀기 -------------------------------------------------------
def speech_folder():
    """풀어 둔 Speech Commands 폴더(현재 폴더의 data/ 아래)"""
    return Path.cwd() / "data" / config.SPEECH_FOLDER


def download(url, path, timeout):
    """url을 path로 받는다. 끊기면 반쯤 받은 파일을 남기지 않는다"""
    import urllib.request

    part = path.with_name(path.name + ".part")
    try:
        with urllib.request.urlopen(url, timeout=timeout) as answer:
            with open(part, "wb") as file:
                copy_with_progress(answer, file)
    except OSError:
        part.unlink(missing_ok=True)
        raise
    part.rename(path)


def fetch_speech(folder=None):
    """압축 파일을 받아 지문을 확인하고 푼다. 풀어 둔 폴더가 있으면 그대로"""
    import tarfile

    folder = Path(folder or speech_folder())
    if (folder / "testing_list.txt").exists():
        print("풀어 둔 폴더 있음:", folder.name)
        return folder
    archive = folder.with_name(Path(config.SPEECH_URL).name)
    archive.parent.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        start = time.perf_counter()
        print(f"받는 중(약 {config.SPEECH_BYTES / 1e9:.2f}GB):",
              config.SPEECH_URL)
        download(config.SPEECH_URL, archive, config.SPEECH_TIMEOUT)
        print(f"받기 {time.perf_counter() - start:.0f}초")
    found = file_sha256(archive)
    if found != config.SPEECH_SHA256:
        raise ValueError(
            f"sha256 다름: 받은 파일 {found[:12]}…, 책 "
            f"{config.SPEECH_SHA256[:12]}…. 받다가 깨졌을 수 있으니 "
            f"{archive.name} 파일을 지우고 다시 실행하세요")
    print(f"sha256 같음: {found[:12]}…(책이 받은 파일과 같음)")
    start = time.perf_counter()
    with tarfile.open(archive) as tar:
        tar.extractall(folder, filter="data")  # 폴더 밖에 쓰지 않게
    print(f"풀기 {time.perf_counter() - start:.0f}초")
    return folder


# ---- 파일 표·화자·공식 나누기 -----------------------------------------
def speaker_of(clip_id):
    """파일 이름 앞 8자리 = 화자 표시(녹음 세션 ID)"""
    return Path(clip_id).name.split("_nohash_")[0]


def read_list(path):
    return set(Path(path).read_text(encoding="utf-8").split())


def label_of(word):
    """단어 → 네 갈래 이름(yes·no 말고는 모두 '모르는 말')"""
    return word if word in SPEECH else "모르는 말"


def speech_table(folder):
    """단어 녹음마다 id(단어/파일)·단어·화자·세트·갈래

    세트는 배포처의 두 목록으로 정한다(목록에 없으면 학습)
    """
    folder = Path(folder)
    valid = read_list(folder / "validation_list.txt")
    test = read_list(folder / "testing_list.txt")
    rows = []
    words = sorted(p for p in folder.iterdir()
                   if p.is_dir() and not p.name.startswith("_"))
    for word in words:
        for wav in sorted(word.glob("*.wav")):
            clip_id = f"{word.name}/{wav.name}"
            split = ("검증" if clip_id in valid
                     else "테스트" if clip_id in test else "학습")
            rows.append((clip_id, word.name, speaker_of(clip_id), split))
    table = pd.DataFrame(rows, columns=["id", "word", "speaker", "split"])
    table["label"] = table["word"].map(label_of)
    return table


def split_counts(table):
    """세트마다 갈래별 녹음 수와 화자 수"""
    counts = pd.crosstab(table["label"], table["split"])
    counts = counts.reindex(index=LABELS[:3], columns=SPLITS)
    counts.loc["화자 수"] = [table.loc[table["split"] == s, "speaker"]
                           .nunique() for s in SPLITS]
    return counts.reset_index().rename(columns={"label": "갈래"})


def random_resplit(samples, seed=config.SEED):
    """틀린 장면: 학습·테스트의 말소리를 섞어 무작위로 다시 나눈다

    갈래마다 테스트 개수는 그대로, 화자는 보지 않는다. 무음 조각과
    검증 세트는 그대로 둔다
    """
    mixed = samples[samples["split"] != "검증"].copy()
    rng = np.random.default_rng(seed)
    for label in LABELS[:3]:
        rows = mixed.index[mixed["label"] == label]
        tests = int((mixed.loc[rows, "split"] == "테스트").sum())
        picked = rng.permutation(rows)
        mixed.loc[picked[:tests], "split"] = "테스트"
        mixed.loc[picked[tests:], "split"] = "학습"
    return mixed


def holdout_score(model, features, table, labels, cut):
    """table의 학습 행으로 배우고 테스트 행의 가정 비용·정확도"""
    train = table[table["split"] == "학습"]
    test = table[table["split"] == "테스트"]
    proba = fit_proba(model, features.loc[train["id"]].to_numpy(),
                      train["label"].to_numpy(),
                      features.loc[test["id"]].to_numpy())
    answer, sure = top_answer(proba_frame(test["id"], proba))
    y = labels.loc[test["id"]].to_numpy()
    return {"cost": ars_cost_1000(y, decide(answer, sure, cut)),
            "accuracy": float((answer == y).mean())}


def shared_speakers(table, first, second):
    """두 세트에 함께 나온 화자 수"""
    a = set(table.loc[table["split"] == first, "speaker"])
    b = set(table.loc[table["split"] == second, "speaker"])
    return len(a & b)


# ---- 무음 조각 --------------------------------------------------------
def noise_files(folder):
    return sorted((Path(folder) / NOISE_DIR).glob("*.wav"))


@functools.lru_cache(maxsize=8)
def read_noise(path):
    """긴 잡음 파일 하나를 통째로 읽는다(여러 조각이 같이 쓴다)"""
    import librosa

    y, _ = librosa.load(path, sr=config.SAMPLE_RATE)
    return y


def make_silence(folder, split, count, seed=config.SEED):
    """잡음 파일에서 1초 조각 count개(책이 만든 '무음', seed 고정)

    파일을 돌아가며 고르고, 세트마다 정해 둔 구간(NOISE_PARTS) 안에서만
    시작점을 뽑는다. id는 '_background_noise_/파일@시작 표본'
    """
    import soundfile

    files = noise_files(folder)
    lo, hi = config.NOISE_PARTS[split]
    rng = np.random.default_rng(seed)
    rows, used = [], set()
    for i in range(count):
        path = files[i % len(files)]
        frames = soundfile.info(path).frames
        first = int(frames * lo)
        last = int(frames * hi) - config.SAMPLE_RATE
        start = int(rng.integers(first, last + 1))
        while (path.name, start) in used:  # 같은 조각은 한 번만
            start = int(rng.integers(first, last + 1))
        used.add((path.name, start))
        rows.append((f"{NOISE_DIR}/{path.name}@{start}", "_silence_",
                     f"{path.stem}-{split}", split, "무음"))
    return pd.DataFrame(rows, columns=["id", "word", "speaker", "split",
                                       "label"])


# ---- 표본 ------------------------------------------------------------
def ars_sample(table, size, ratio=None, seed=config.SEED):
    """갈래 비율(ratio, 기본 ARS 비율)대로 size건을 층화로 뽑는다"""
    ratio = ratio or config.ARS_RATIO
    parts = []
    for label, share in ratio.items():
        pool = table[table["label"] == label]
        parts.append(pool.sample(round(size * share), random_state=seed))
    return pd.concat(parts, ignore_index=True)


def make_samples(table, folder, seed=config.SEED):
    """학습(갈래마다 1,000건)·검증·테스트(ARS 비율) 표본 한 표

    단어 녹음은 공식 세트 안에서만 뽑아 화자가 세트를 넘지 않는다
    """
    each = config.TRAIN_PER_LABEL
    sizes = {"학습": None, "검증": config.VALID_ROWS,
             "테스트": config.TEST_ROWS}
    parts = []
    for split, size in sizes.items():
        ratio = (dict.fromkeys(LABELS, 1 / len(LABELS)) if size is None
                 else config.ARS_RATIO)
        size = size or each * len(LABELS)
        quiet = make_silence(folder, split, round(size * ratio["무음"]),
                             seed)
        words = table[table["split"] == split]
        parts.append(ars_sample(pd.concat([words, quiet]), size, ratio,
                                seed))
    return pd.concat(parts, ignore_index=True)


def samples_path():
    return config.SAVED_DIR / "ch08-samples.csv.gz"


def save_samples(samples):
    """표본 표(녹음 id·갈래·화자·세트, 소리는 없음)를 저장한다"""
    samples.to_csv(samples_path(), index=False,
                   compression={"method": "gzip", "mtime": 0})


def read_samples():
    """책이 저장한 표본 표(짧은 길은 녹음 없이 이것으로 채점)"""
    return pd.read_csv(samples_path(), keep_default_na=False)


def same_samples(samples):
    """다시 뽑은 표본이 책의 저장 표본과 같은지. 다르면 멈춘다"""
    saved = read_samples()
    if not samples["id"].reset_index(drop=True).equals(saved["id"]):
        raise ValueError("표본이 책과 다름: 데이터 폴더·seed 확인")
    print(f"책과 같은 표본: {len(samples):,}건(학습·검증·테스트)")
    return saved


# ---- 읽기 ------------------------------------------------------------
def load_clip(folder, clip_id):
    """녹음 하나를 16kHz 1초(16,000개)로. 짧으면 뒤를 0으로 채운다"""
    import librosa

    if "@" in clip_id:  # 책이 자른 무음 조각
        name, start = clip_id.split("@")
        y = read_noise(str(Path(folder) / name))
        y = y[int(start):int(start) + config.SAMPLE_RATE]
    else:
        y, _ = librosa.load(Path(folder) / clip_id, sr=config.SAMPLE_RATE)
    return librosa.util.fix_length(y, size=config.SAMPLE_RATE)


def load_clips(folder, ids):
    """녹음 여러 개 → (개수, 16,000) 배열(ids 순서)"""
    return np.stack([load_clip(folder, i) for i in ids])


# ---- 그림·특징 --------------------------------------------------------
def mel_image(y):
    """멜 스펙트로그램(dB): 64칸(낮은 소리 → 높은 소리) × 101칸(시간)"""
    import librosa

    mel = librosa.feature.melspectrogram(
        y=y, sr=config.SAMPLE_RATE, n_fft=config.N_FFT,
        hop_length=config.HOP, n_mels=config.PICTURE_MELS)
    return librosa.power_to_db(mel, ref=np.max)


def picture_data(y, clip_id, label):
    """그림 재료: 10ms마다 파형의 최저·최고와 멜 스펙트로그램(dB)

    소리 자체가 아니라 그림만 다시 그릴 수 있는 요약이다
    """
    steps = y[: config.SAMPLE_RATE].reshape(-1, config.HOP)
    return {"id": clip_id, "label": label,
            "low": np.round(steps.min(axis=1), 4).tolist(),
            "high": np.round(steps.max(axis=1), 4).tolist(),
            "mel_db": np.round(mel_image(y), 1).tolist()}


def pictures_path():
    return config.SAVED_DIR / "ch08-pictures.json"


def save_pictures(pictures):
    pictures_path().write_text(json.dumps(pictures) + "\n",
                               encoding="utf-8")


def read_pictures():
    """책이 저장한 그림 재료(녹음 없이 첫 그림을 그린다)"""
    return json.loads(pictures_path().read_text(encoding="utf-8"))


MFCC_NAMES = [f"{kind}{i + 1}_{stat}" for kind in ("mfcc", "delta")
              for stat in ("평균", "표준편차") for i in range(config.N_MFCC)]


def mfcc_stats(y):
    """MFCC 20개와 그 변화량(델타)의 시간 평균·표준편차 → 숫자 80개"""
    import librosa

    mfcc = librosa.feature.mfcc(
        y=y, sr=config.SAMPLE_RATE, n_mfcc=config.N_MFCC,
        n_fft=config.N_FFT, hop_length=config.HOP,
        n_mels=config.MFCC_MELS)
    delta = librosa.feature.delta(mfcc)
    return np.concatenate([mfcc.mean(axis=1), mfcc.std(axis=1),
                           delta.mean(axis=1), delta.std(axis=1)])


def mfcc_table(clips, ids):
    """녹음 배열 → MFCC 통계 표(행 = 녹음 id, 칸 80개)"""
    rows = [mfcc_stats(y) for y in clips]
    return pd.DataFrame(rows, index=list(ids), columns=MFCC_NAMES)


def loudness(clips):
    """녹음마다 소리 크기(RMS, 제곱 평균의 제곱근)"""
    return np.sqrt(np.mean(np.square(clips), axis=1))


def quiet_cut(level, quiet):
    """소리 크기 문턱 하나로 무음을 가를 때 가장 잘 맞는 문턱

    level 아래면 무음이라고 한다. 문턱 후보는 level의 백분위 201개
    """
    cuts = np.quantile(level, np.linspace(0, 1, 201))
    hits = [((level < cut) == quiet).mean() for cut in cuts]
    return float(cuts[int(np.argmax(hits))])


def clip_frames(folder, ids):
    """녹음 파일마다 원래 길이(표본 수). 무음 조각은 1초"""
    import soundfile

    return np.array([config.SAMPLE_RATE if "@" in i
                     else soundfile.info(Path(folder) / i).frames
                     for i in ids])


# ---- 거절 임곗값과 가정 비용 --------------------------------------------
def top_answer(proba):
    """확률 표(칸 = 네 갈래) → 가장 큰 갈래와 그 확률"""
    proba = proba[list(LABELS)]
    return proba.idxmax(axis=1).to_numpy(), proba.max(axis=1).to_numpy()


def decide(answer, sure, cut):
    """yes·no이고 확신이 cut 이상이면 그대로 처리, 아니면 넘김"""
    answer = np.asarray(answer, dtype=object)
    sure = np.nan_to_num(np.asarray(sure, dtype=float))
    act = np.isin(answer, SPEECH) & (sure >= cut)
    return np.where(act, answer, HANDOVER)


def ars_costs(y, done, wrong=None, handover=None):
    """녹음마다 가정 비용: 맞힘 0원, 넘김 500원, 잘못 처리 5,000원"""
    wrong = config.WRONG_COST if wrong is None else wrong
    handover = config.HANDOVER_COST if handover is None else handover
    y, done = np.asarray(y, dtype=object), np.asarray(done, dtype=object)
    return np.where(done == HANDOVER, handover,
                    np.where(done == y, config.RIGHT_COST, wrong))


def ars_cost_1000(y, done, ratio=None, wrong=None, handover=None):
    """1,000건당 가정 비용(원). 갈래마다 평균을 ARS 비율로 섞는다

    표본이 이미 ARS 비율이면 그냥 평균과 같다. 비율이 다른 묶음
    (흔들림 범위를 재는 조각)도 같은 비율로 맞춰 견줄 수 있다
    """
    ratio = ratio or config.ARS_RATIO
    y = np.asarray(y, dtype=object)
    costs = ars_costs(y, done, wrong, handover)
    total = sum(share * costs[y == label].mean()
                for label, share in ratio.items() if (y == label).any())
    used = sum(share for label, share in ratio.items()
               if (y == label).any())
    return int(round(total / used * 1000))


def ars_rates(y, done):
    """넘김 비율과 잘못 알아들음(잘못 처리) 비율"""
    y, done = np.asarray(y, dtype=object), np.asarray(done, dtype=object)
    handed = done == HANDOVER
    return {"넘김": float(handed.mean()),
            "잘못": float(((done != y) & ~handed).mean())}


def reject_table(y, answer, sure, cuts=None, wrong=None):
    """임곗값 후보마다 1,000건당 가정 비용·넘김 비율·잘못 비율"""
    cuts = config.REJECT_CUTS if cuts is None else cuts
    rows = []
    for cut in cuts:
        done = decide(answer, sure, cut)
        rates = ars_rates(y, done)
        rows.append({"임곗값": cut,
                     "가정 비용": ars_cost_1000(y, done, wrong=wrong),
                     "넘김 비율": rates["넘김"],
                     "잘못 비율": rates["잘못"]})
    return pd.DataFrame(rows)


def pick_reject(y, answer, sure, cuts=None, wrong=None):
    """검증 세트 가정 비용이 가장 낮은 거절 임곗값(같으면 낮은 값)"""
    table = reject_table(y, answer, sure, cuts, wrong)
    return float(table.loc[table["가정 비용"].idxmin(), "임곗값"]), table


# ---- 분류기(MFCC·임베딩 + 로지스틱·트리) --------------------------------
@dataclass
class AudioRun:
    """한 방법의 결과: 설정·시간과 녹음마다 네 갈래 확률

    valid·test는 id + 네 갈래 확률, folds는 id·fold + 확률(흔들림 범위:
    학습+검증을 화자 묶음 5조각으로 나눠 넷으로 배우고 하나로 잼)
    """
    name: str
    settings: dict
    fit_seconds: float
    one_seconds: float
    valid: pd.DataFrame
    test: pd.DataFrame
    folds: pd.DataFrame
    model: object = None  # 학습 세트로 배운 모델(저장하지 않음)


def proba_frame(ids, proba):
    table = pd.DataFrame(np.round(proba, 4), columns=list(LABELS))
    table.insert(0, "id", list(ids))
    return table


def ordered_proba(model, X):
    """배운 모델의 네 갈래 확률(칸 순서 LABELS)"""
    order = [list(model.classes_).index(label) for label in LABELS]
    return model.predict_proba(X)[:, order]


def fit_proba(model, X, y, X_new):
    """새로 배우고 X_new의 네 갈래 확률"""
    return ordered_proba(clone(model).fit(X, y), X_new)


def fold_proba(model, X, y, groups, seed=config.SEED):
    """화자 묶음 5조각: 넷으로 배우고 남은 하나의 확률을 다섯 번"""
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True,
                                 random_state=seed)
    parts = []
    for no, (fit_rows, eval_rows) in enumerate(folds.split(X, y, groups)):
        proba = fit_proba(model, X[fit_rows], y[fit_rows], X[eval_rows])
        part = proba_frame(eval_rows, proba).rename(columns={"id": "row"})
        parts.append(part.assign(fold=no))
    return pd.concat(parts).sort_values("row")


def fit_run(name, model, features, samples, settings=None):
    """features(행 = 녹음 id)로 학습 세트에서 배우고 검증·테스트 확률

    흔들림 범위용으로 학습+검증을 화자 묶음 5조각으로도 다시 배운다
    """
    part = {s: samples[samples["split"] == s] for s in SPLITS}
    X = {s: features.loc[part[s]["id"]].to_numpy() for s in SPLITS}
    y = {s: part[s]["label"].to_numpy() for s in SPLITS}
    start = time.perf_counter()
    fitted = clone(model).fit(X["학습"], y["학습"])
    fit_seconds = time.perf_counter() - start
    valid, test = (ordered_proba(fitted, X[s]) for s in ("검증", "테스트"))
    pool = pd.concat([part["학습"], part["검증"]])
    oof = fold_proba(model, np.vstack([X["학습"], X["검증"]]),
                     pool["label"].to_numpy(), pool["speaker"].to_numpy())
    oof.insert(0, "id", pool["id"].to_numpy()[oof.pop("row")])
    return AudioRun(name, settings or {}, fit_seconds, 0.0,
                    proba_frame(part["검증"]["id"], valid),
                    proba_frame(part["테스트"]["id"], test),
                    oof.reset_index(drop=True), fitted)


def fold_costs(run, labels, cut, wrong=None):
    """흔들림 범위: 다섯 조각마다 ARS 비율로 맞춘 1,000건당 가정 비용"""
    costs = []
    for _, part in run.folds.groupby("fold"):
        answer, sure = top_answer(part)
        y = labels.loc[part["id"]].to_numpy()
        costs.append(ars_cost_1000(y, decide(answer, sure, cut),
                                   wrong=wrong))
    return costs


def run_choice(run, labels, wrong=None):
    """검증 세트로 거절 임곗값을 고르고 테스트를 채점한다

    돌려주는 것: 임곗값(cut)·검증 비용·테스트 1,000건당 비용·넘김/잘못
    비율·녹음마다 처리 결과(done)·테스트 정답(y)·가장 큰 갈래와 확률
    """
    answer, sure = top_answer(run.valid)
    y_valid = labels.loc[run.valid["id"]].to_numpy()
    cut, table = pick_reject(y_valid, answer, sure, wrong=wrong)
    answer, sure = top_answer(run.test)
    return choice_on_test(cut, table, labels.loc[run.test["id"]],
                          answer, sure, wrong)


def choice_on_test(cut, table, y, answer, sure, wrong=None):
    y = np.asarray(y, dtype=object)
    done = decide(answer, sure, cut)
    valid_cost = int(table.loc[table["임곗값"] == cut, "가정 비용"].iloc[0])
    return {"cut": cut, "valid_cost": valid_cost,
            "cost": ars_cost_1000(y, done, wrong=wrong),
            **ars_rates(y, done), "done": done, "y": y,
            "answer": answer, "sure": sure}


def llm_choice(valid, test, labels, wrong=None):
    """LLM: 검증 답으로 임곗값을 고르고 회차마다 테스트를 채점한다

    가운데 회차(가정 비용 순서로 가운데)의 채점 결과에 회차 표를 붙인다
    """
    y_valid = labels.loc[valid["id"]].to_numpy()
    cut, table = pick_reject(y_valid, valid["answer"], valid["sure"],
                             wrong=wrong)
    runs = llm_runs(test, labels, cut, wrong)
    middle = int(runs.sort_values("가정 비용").iloc[len(runs) // 2]["회차"])
    part = test[test["run"] == middle]
    choice = choice_on_test(cut, table, labels.loc[part["id"]],
                            part["answer"].to_numpy(),
                            part["sure"].to_numpy(), wrong)
    return {**choice, "runs": runs, "middle": middle}


def run_folder():
    return config.SAVED_DIR / "ch08-runs"


def save_audio_run(run, name=None):
    """확률·시간·설정을 saved/ch08-runs/에 저장한다(특징·가중치는 없음)"""
    name = name or run.name
    folder = run_folder()
    folder.mkdir(parents=True, exist_ok=True)
    meta = {"name": run.name, "settings": run.settings,
            "fit_seconds": round(run.fit_seconds, 1),
            "one_seconds": round(run.one_seconds, 4)}
    (folder / f"{name}.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8")
    both = pd.concat([run.valid.assign(part="valid", fold=-1),
                      run.test.assign(part="test", fold=-1),
                      run.folds.assign(part="folds")])
    both.to_csv(folder / f"{name}.csv.gz", index=False,
                compression={"method": "gzip", "mtime": 0})


def load_audio_run(name):
    """save_audio_run으로 저장한 결과를 읽는다(다시 배우지 않음)"""
    folder = run_folder()
    meta = json.loads((folder / f"{name}.json").read_text("utf-8"))
    both = pd.read_csv(folder / f"{name}.csv.gz")
    parts = {p: both[both["part"] == p].drop(columns="part")
             .reset_index(drop=True) for p in ("valid", "test", "folds")}
    for p in ("valid", "test"):
        parts[p] = parts[p].drop(columns="fold")
    folds = parts["folds"][["id", *LABELS, "fold"]]
    return AudioRun(meta["name"], meta["settings"], meta["fit_seconds"],
                    meta["one_seconds"], parts["valid"], parts["test"],
                    folds)


def same_run(run, name):
    """새로 잰 확률이 책의 저장 결과와 같은가(소수 넷째 자리까지)"""
    saved = load_audio_run(name)
    return all(np.allclose(getattr(run, p)[list(LABELS)],
                           getattr(saved, p)[list(LABELS)], atol=1e-3)
               for p in ("valid", "test", "folds"))


def keep_run(run, name):
    """책의 저장 결과가 있으면 같은지 알리고, 없으면 저장한다"""
    path = run_folder() / f"{name}.json"
    if path.exists():
        print(f"책의 저장 결과와 같은 확률: {same_run(run, name)}"
              f"(saved/ch08-runs/{name})")
    else:
        save_audio_run(run, name)
        print(f"저장: saved/ch08-runs/{name}")


def one_by_one(work, clips, count=20):
    """녹음을 한 건씩 count번 처리한 시간의 가운데 값(초, ARS 응답)"""
    seconds = []
    for y in clips[:count]:
        start = time.perf_counter()
        work(y)
        seconds.append(time.perf_counter() - start)
    return float(np.median(seconds))


# ---- 사전학습 오디오 모델 임베딩 ----------------------------------------
def load_audio_model(name, revision):
    """특징 추출기와 모델 본체(분류 머리 없음)를 커밋 해시로 불러온다"""
    import os

    # .bin만 있는 커밋에서 고정 커밋 밖의 변환본을 따로 받지 않게 한다
    os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "1")
    from transformers import AutoFeatureExtractor, AutoModel

    extractor = AutoFeatureExtractor.from_pretrained(name,
                                                     revision=revision)
    options = {"use_safetensors": False} if name in config.BIN_ONLY else {}
    model = AutoModel.from_pretrained(name, revision=revision, **options)
    return extractor, model.eval()


def embed_clips(clips, extractor, model, batch=None):
    """녹음마다 마지막 층 출력을 시간으로 평균한 숫자 768개(임베딩)"""
    import torch

    batch = batch or config.EMBED_BATCH
    parts = []
    for i in range(0, len(clips), batch):
        inputs = extractor(list(clips[i:i + batch]),
                           sampling_rate=config.SAMPLE_RATE,
                           return_tensors="pt")
        with torch.inference_mode():
            hidden = model(**inputs).last_hidden_state
        parts.append(hidden.mean(dim=1).numpy())
    return np.vstack(parts)


# ---- LLM(오디오 입력) ---------------------------------------------------
AUDIO_HEAD = ("1초짜리 영어 녹음입니다. 들리는 말이 yes인지 no인지 "
              "고르세요. 다른 말이면 '모르는 말', 말소리가 없으면 "
              "'무음'으로 답하세요.")
AUDIO_SCHEMA = {
    "type": "object",
    "properties": {
        "단어": {"type": "string", "enum": list(LABELS)},
        "확신도": {"type": "number", "minimum": 0, "maximum": 1},
    },
    "required": ["단어", "확신도"],
}
AUDIO_CALL_LOG = "ch08-calls.json"  # 8장 호출 수 기록(saved/llm/)


class AudioCallLimitError(RuntimeError):
    """8장 호출 상한에 닿음"""


def wav_bytes(y):
    """1초 배열 → 16비트 모노 WAV 파일 내용(보낼 때 쓴다)"""
    pcm = np.clip(np.round(np.asarray(y) * 32768), -32768, 32767)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(config.SAMPLE_RATE)
        out.writeframes(pcm.astype("<i2").tobytes())
    return buffer.getvalue()


def call_audio(key, wav, prompt=AUDIO_HEAD):
    """녹음과 글을 함께 보내 JSON 답을 한 번 받는다"""
    from google import genai
    from google.genai import types

    options = types.HttpOptions(timeout=config.TIMEOUT_MS)
    setup = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_json_schema=AUDIO_SCHEMA)
    sound = types.Part.from_bytes(data=wav, mime_type="audio/wav")
    with genai.Client(api_key=key, http_options=options) as client:
        return client.models.generate_content(
            model=config.GEMINI_MODEL, contents=[sound, prompt],
            config=setup)


def parse_word(text):
    """응답 글을 검사해 {단어, 확신도}로. 형식·값이 틀리면 None"""
    try:
        answer = json.loads(text or "")
    except json.JSONDecodeError:
        return None
    if not isinstance(answer, dict):
        return None
    word, sure = answer.get("단어"), answer.get("확신도")
    if word not in LABELS or isinstance(sure, bool):
        return None
    if not isinstance(sure, (int, float)) or not 0 <= sure <= 1:
        return None
    return {"단어": word, "확신도": float(sure)}


def audio_usage(response):
    """토큰 수(사고 토큰이 없으면 0)와 그중 오디오 토큰"""
    usage = usage_of(response)
    if usage is None:
        return None
    usage = {name: value or 0 for name, value in usage.items()}
    details = response.usage_metadata.prompt_tokens_details or []
    usage["audio_tokens"] = sum(
        d.token_count or 0 for d in details
        if getattr(d.modality, "value", d.modality) == "AUDIO")
    return usage


def live_audio(key, wav, ids):
    """실제로 한 건 묻고 저장 응답 한 줄로 만든다(다시 묻지 않음)"""
    start = time.perf_counter()
    response = call_audio(key, wav)
    seconds = round(time.perf_counter() - start, 3)
    parsed = parse_word(response.text)
    clip_id, kind, run = ids
    record = {"id": clip_id, "kind": kind, "run": run,
              "model": config.GEMINI_MODEL,
              "model_version": response.model_version,
              "date": datetime.date.today().isoformat(),
              "tier": config.KEY_TIER or "unknown",
              "prompt_sha": sha(AUDIO_HEAD),
              "audio_sha": hashlib.sha256(wav).hexdigest(),
              "parsed": parsed, "tries": 1, "seconds": seconds,
              "usage": audio_usage(response)}
    if parsed is None:  # 깨진 답은 앞부분만 남긴다(소리는 남기지 않음)
        record["bad"] = (response.text or "")[:60]
    return record


def audio_calls_path():
    return config.SAVED_DIR / "llm" / AUDIO_CALL_LOG


def audio_calls_used():
    """8장에서 지금까지 보낸 횟수(사전 확인 포함, 실패한 요청도 센다)"""
    path = audio_calls_path()
    if not path.exists():
        return config.AUDIO_CALLS_BEFORE
    return json.loads(path.read_text(encoding="utf-8"))["used"]


def count_audio_call():
    """보내기 직전에 한 번 센다. 상한에 닿았으면 보내지 않고 멈춘다"""
    used = audio_calls_used()
    if used >= config.AUDIO_CALL_LIMIT:
        raise AudioCallLimitError(
            f"호출 상한 {config.AUDIO_CALL_LIMIT:,}번에 닿음(지금까지 "
            f"{used:,}번): 멈추고 저자에게 알림")
    path = audio_calls_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"limit": config.AUDIO_CALL_LIMIT,
              "before": config.AUDIO_CALLS_BEFORE, "used": used + 1}
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")


def save_audio(key, wav, ids, waits=5, pause=60):
    """저장 응답을 만들 때: 한도 초과·서버 오류면 쉬고 다시 묻는다"""
    import httpx
    from google.genai import errors

    for wait in range(waits):
        count_audio_call()
        try:
            return live_audio(key, wav, ids)
        except (errors.APIError, httpx.TimeoutException) as error:
            if not worth_retry(error) or wait == waits - 1:
                raise
            print(f"{type(error).__name__}: {pause}초 쉬고 다시 물음")
            time.sleep(pause)


def audio_row(item, clip_id, run, source):
    """저장 응답 한 줄 → 결과 표 한 줄(깨진 답은 단어 없음 → 넘김)"""
    parsed = item.get("parsed") or {}
    usage = item.get("usage") or {}
    return {
        "id": clip_id, "run": run, "source": source,
        "answer": parsed.get("단어"), "sure": parsed.get("확신도", np.nan),
        "ok": bool(parsed),
        "input_tokens": usage.get("input_tokens") or 0,
        "audio_tokens": usage.get("audio_tokens") or 0,
        "output_tokens": (usage.get("output_tokens") or 0)
        + (usage.get("thoughts_tokens") or 0),
        "seconds": item.get("seconds", 0.0),
    }


def llm_audio(ids, cache="ch08-test", runs=1, live=0, save=False,
              sound=None):
    """녹음마다 Gemini 답(단어·확신도)을 표로 돌려준다

    키가 없으면 저장 응답만 읽는다(녹음이 없어도 됨). 키가 있고 live>0
    이면 1회차 앞 live건만 실제로 묻는다(저장하지 않음). save=True면
    저장 응답이 없는 건만 물어 파일에 더한다(저자이 만들 때만).
    실제로 물을 때는 sound(id → 1초 배열)가 필요하다
    """
    saved = read_cache(cache)
    key = find_key() if (live or save) else None
    if not saved and not key:
        raise FileNotFoundError(f"저장 응답 파일 없음: {cache_path(cache)}")
    rows, called = [], 0
    for run in range(1, runs + 1):
        for i, clip_id in enumerate(ids):
            id_run = (clip_id, "zero", run)
            item, source = saved.get(id_run), "저장"
            if key and not save and run == 1 and i < live:
                item = live_audio(key, wav_bytes(sound(clip_id)), id_run)
                source, called = "실제", called + 1
            elif item is None and key and save:
                item = save_audio(key, wav_bytes(sound(clip_id)), id_run)
                append_cache(cache, item)
                saved[id_run] = item
                source, called = "실제", called + 1
            if item is None:
                raise FileNotFoundError(
                    f"저장 응답 없음: {cache_path(cache).name} "
                    f"id={clip_id} {run}회")
            if item["prompt_sha"] != sha(AUDIO_HEAD):
                print(f"주의: 보낸 글이 저장 응답과 다름(id={clip_id})")
            rows.append(audio_row(item, clip_id, run, source))
    table = pd.DataFrame(rows)
    print(llm_source_line(table, saved, called))
    return table


def llm_source_line(table, saved, called):
    """결과 출처 한 줄: 실제 호출 수, 저장 응답 실행일·모델, 형식 깨짐"""
    stored = int((table["source"] == "저장").sum())
    dates = sorted({item["date"] for item in saved.values()})
    when = f"{dates[0]}~{dates[-1]}" if len(dates) > 1 else "".join(dates)
    line = f"실제 호출 {called}건 · 저장 응답 {stored:,}건"
    if stored:
        line += f"({when}, {config.GEMINI_MODEL})"
    return line + f" · 형식 깨짐 {int((~table['ok']).sum())}건"


def llm_runs(answers, labels, cut, wrong=None):
    """회차마다 1,000건당 가정 비용·넘김 비율·잘못 비율·형식 깨짐"""
    rows = []
    for run, part in answers.groupby("run"):
        y = labels.loc[part["id"]].to_numpy()
        done = decide(part["answer"], part["sure"], cut)
        rates = ars_rates(y, done)
        rows.append({"회차": run,
                     "가정 비용": ars_cost_1000(y, done, wrong=wrong),
                     "넘김 비율": rates["넘김"], "잘못 비율": rates["잘못"],
                     "형식 깨짐": int((~part["ok"]).sum()),
                     "호출 초(가운데)": part["seconds"].median()})
    return pd.DataFrame(rows)
