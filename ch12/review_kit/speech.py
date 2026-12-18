"""9장 받아쓰기(STT)·합성 음성(TTS) 검수

데이터: Zeroth-Korean(OpenSLR 40, Lucas Jo·Wonkyum Lee, CC BY 4.0)
테스트 분할 457발화. 음성 파일은 저장소에 넣지 않고 Hugging Face
미러에서 커밋을 고정해 받는다. 책이 바꾼 점: 테스트 분할만 쓰고,
정답 글은 saved/ch09-utts.csv에 옮겨 두었다(음성 없음).
8장 audio.py의 함수는 바꾸지 않고 가져다 쓴다(wav_bytes·mel_image 등)
"""
import datetime
import functools
import hashlib
import io
import json
import re
import time
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from .audio import wav_bytes
from .classify import append_cache, cache_path, read_cache, sha
from .llm import find_key, usage_of
from .vision import fallback_reason, worth_retry

RATE = config.SAMPLE_RATE  # 받아쓰기 모델이 듣는 표본화율 16,000Hz
UTTS_FILE = "ch09-utts.csv"  # 발화 id·화자·길이·정답 글
STT_DIR = "ch09-stt"  # Whisper 받아쓰기 저장(saved/ 아래)
TTS_DIR = "ch09-tts"  # 합성 음성(FLAC)과 합성 기록
LISTEN_FILE = "ch09-listening.csv"  # 저자 청취 점수(오면 넣는다)
SCRIPT_FILE = "ch09-script.csv"  # 작가 녹음 대본(번호·표기)


# ---- 공개 음성 받기·읽기 ---------------------------------------------
def zeroth_file():
    """받아 둘 Parquet 경로(현재 폴더의 data/ 아래)"""
    return Path.cwd() / "data" / "zeroth" / config.ZEROTH_FILE


def fetch_zeroth():
    """테스트 분할 Parquet만 커밋 고정으로 받고 지문을 확인한다"""
    from huggingface_hub import hf_hub_download

    path = zeroth_file()
    if not path.exists():
        print(f"받는 중(약 {config.ZEROTH_BYTES / 1e6:.0f}MB): "
              f"{config.ZEROTH_REPO}@{config.ZEROTH_REVISION[:7]}")
        hf_hub_download(config.ZEROTH_REPO, config.ZEROTH_FILE,
                        repo_type="dataset",
                        revision=config.ZEROTH_REVISION,
                        local_dir=path.parents[1])
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != config.ZEROTH_SHA256:
        raise ValueError(f"sha256 다름: 받은 파일 {digest[:12]}…, 책 "
                         f"{config.ZEROTH_SHA256[:12]}…. {path.name}을 "
                         "지우고 다시 실행하세요")
    print(f"sha256 같음: {digest[:12]}…(책이 받은 파일과 같음)")
    return path


def read_zeroth(path):
    """Parquet → 발화 표(id·화자·정답 글·길이)와 {id: 16kHz 배열}"""
    import soundfile as sf

    table = pd.read_parquet(path)
    sounds, rows = {}, []
    for item in table.itertuples():
        y, rate = sf.read(io.BytesIO(item.audio["bytes"]),
                          dtype="float32")
        if rate != RATE:
            raise ValueError(f"표본화율 {rate}Hz: {item.id}")
        sounds[item.id] = y
        rows.append({"id": item.id, "speaker": item.speaker_id,
                     "seconds": round(len(y) / RATE, 3),
                     "text": item.text})
    return pd.DataFrame(rows), sounds


def utts_path():
    return config.SAVED_DIR / UTTS_FILE


def save_utts(utts):
    utts.to_csv(utts_path(), index=False)
    print("저장:", utts_path())


def read_utts():
    """책이 저장한 발화 표(음성 없음)"""
    return pd.read_csv(utts_path(), dtype={"id": str})


def same_utts(utts):
    """받은 발화 표가 책의 표와 같은지 한 줄로"""
    saved = read_utts()
    same = utts.reset_index(drop=True).equals(saved)
    print(f"책과 같은 발화 표: {same}({len(utts):,}발화)")
    return same


def load_utt(source, rate=RATE):
    """음성 파일(경로나 내용) → 받아쓰기 모델용 16kHz 모노 배열"""
    import librosa

    if isinstance(source, bytes):
        source = io.BytesIO(source)
    y, _ = librosa.load(source, sr=rate, mono=True)
    return y


def to_16k(y, rate):
    """합성 음성(44.1kHz·24kHz)을 받아쓰기 모델이 듣는 16kHz로"""
    import librosa

    if rate == RATE:
        return np.asarray(y, dtype=np.float32)
    return librosa.resample(np.asarray(y, dtype=np.float32),
                            orig_sr=rate, target_sr=RATE)


# ---- 정규화 ---------------------------------------------------------
DIGITS = "영일이삼사오육칠팔구"
PLACES = ((1000, "천"), (100, "백"), (10, "십"))
GROUPS = ("", "만", "억", "조")
# '-'로 이은 숫자열(전화번호) 또는 쉼표·소수점이 든 수
NUMBER = re.compile(r"\d+(?:-\d+)+|\d+(?:,\d{3})*(?:\.\d+)?")


def read_small(n):
    """1~9,999를 한자어 수사로: 2016 → 이천십육(1은 '일' 없이 '천')"""
    words = ""
    for size, place in PLACES:
        digit, n = divmod(n, size)
        if digit:
            words += ("" if digit == 1 else DIGITS[digit]) + place
    return words + (DIGITS[n] if n else "")


def read_number(n):
    """정수를 한자어 수사로: 1981 → 천구백팔십일, 20000 → 이만"""
    if n == 0:
        return DIGITS[0]
    words, group = "", 0
    while n:
        n, part = divmod(n, 10_000)
        if part:
            head = "" if (part == 1 and group == 1) else read_small(part)
            words = head + GROUPS[group] + words
        group += 1
    return words


def read_digits(text):
    """숫자를 한 자리씩: '010' → 공일공(0은 정답 표기처럼 '공')"""
    return "".join("공" if d == "0" else DIGITS[int(d)]
                   for d in text if d.isdigit())


def spell_number(text):
    """'5.94' → 오쩜구사, '5.0' → 오쩜공, '289,000' → 이십팔만구천

    0으로 시작하거나 '-'로 이은 숫자열(전화번호)은 한 자리씩 읽는다
    """
    whole, _, fraction = text.replace(",", "").partition(".")
    if "-" in whole or (len(whole) > 1 and whole[0] == "0"):
        return read_digits(whole)
    words = read_number(int(whole))
    if fraction:
        words += "쩜" + read_digits(fraction)
    return words


def spell_numbers(text):
    """글 속 아라비아 숫자를 모두 한자어 수사로, %는 '퍼센트'로"""
    text = NUMBER.sub(lambda m: spell_number(m.group()), text)
    return text.replace("%", "퍼센트")


def keep_letters(text):
    """글자(한글·영문 등)와 숫자만 남긴다: 띄어쓰기·문장부호를 지움"""
    return "".join(ch for ch in unicodedata.normalize("NFKC", text)
                   if unicodedata.category(ch)[0] in "LN").lower()


def normalize_ko(text, level):
    """raw: 그대로 / basic: 띄어쓰기·문장부호 지움 / number: + 숫자 읽기

    고유어 수사('세 개')와 영문 읽기('UBH'/'유비에이치')는 맞추지 못한다
    """
    text = text or ""
    if level == "raw":
        return text
    if level == "number":
        text = spell_numbers(text)
    elif level != "basic":
        raise ValueError(f"정규화 단계 오류: {level!r}")
    return keep_letters(text)


# ---- 글자 오류율(CER) -----------------------------------------------
def edit_distance(ref, hyp):
    """한 글자 바꾸기·빼기·끼우기를 1로 센 최소 횟수(편집 거리)"""
    before = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        now = [i]
        for j, h in enumerate(hyp, 1):
            now.append(min(before[j] + 1,  # 정답 글자가 빠짐
                           now[j - 1] + 1,  # 없는 글자가 끼어듦
                           before[j - 1] + (r != h)))  # 바꿔 씀
        before = now
    return before[-1]


def align(ref, hyp):
    """두 글을 맞춘 글자 짝 목록: (종류, 정답 글자, 받아쓴 글자)

    종류는 같음 '=' · 바꿔 씀 'S' · 빠짐 'D' · 끼어듦 'I'(그림용)
    """
    rows = [[(0, "")] * (len(hyp) + 1) for _ in range(len(ref) + 1)]
    for i in range(1, len(ref) + 1):
        rows[i][0] = (i, "D")
    for j in range(1, len(hyp) + 1):
        rows[0][j] = (j, "I")
    for i, r in enumerate(ref, 1):
        for j, h in enumerate(hyp, 1):
            same = r == h
            rows[i][j] = min((rows[i - 1][j - 1][0] + (not same),
                              "=" if same else "S"),
                             (rows[i - 1][j][0] + 1, "D"),
                             (rows[i][j - 1][0] + 1, "I"))
    pairs, i, j = [], len(ref), len(hyp)
    while i or j:
        kind = rows[i][j][1]
        r = ref[i - 1] if kind in "=SD" else ""
        h = hyp[j - 1] if kind in "=SI" else ""
        pairs.append((kind, r, h))
        i, j = i - (kind in "=SD"), j - (kind in "=SI")
    return pairs[::-1]


def cer(ref, hyp):
    """CER = 편집 거리 / 정답 글자 수(끼어든 글자가 많으면 1을 넘음)"""
    return edit_distance(ref, hyp) / max(len(ref), 1)


def cer_table(refs, hyps, level):
    """발화마다 편집 거리·정답 글자 수. refs·hyps는 같은 id의 Series"""
    rows = []
    for utt_id, ref in refs.items():
        a = normalize_ko(ref, level)
        b = normalize_ko(hyps.get(utt_id, ""), level)
        rows.append({"id": utt_id, "edits": edit_distance(a, b),
                     "chars": len(a)})
    return pd.DataFrame(rows).set_index("id")


def total_cer(table):
    """모든 발화를 합친 CER(%): 편집 거리 합 / 정답 글자 수 합"""
    return 100 * table["edits"].sum() / table["chars"].sum()


def speaker_parts(utts):
    """화자 번호 순서로 2명씩 묶은 조각 번호(1~5)"""
    speakers = sorted(utts["speaker"].unique())
    size = len(speakers) // config.SPEAKER_PARTS
    part = {s: i // size + 1 for i, s in enumerate(speakers)}
    return utts.set_index("id")["speaker"].map(part)


def part_cers(table, parts):
    """조각마다 CER(%). 최소~최대가 흔들림 범위"""
    return [total_cer(table.loc[parts[parts == p].index])
            for p in sorted(parts.unique())]


def bootstrap_cer(table_a, table_b, n=5000, seed=42):
    """같은 발화의 두 결과로 잰 CER 차이(a-b, %p)의 95% 구간

    발화를 n번 다시 뽑는다(짝지은 부트스트랩)
    """
    ids = table_a.index
    a = table_a["edits"].to_numpy(dtype=float)
    b = table_b.loc[ids, "edits"].to_numpy(dtype=float)
    chars = table_a["chars"].to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(ids), size=(n, len(ids)))
    diffs = 100 * (a - b)[picks].sum(axis=1) / chars[picks].sum(axis=1)
    low, high = np.percentile(diffs, [2.5, 97.5])
    return {"low": round(float(low), 2), "high": round(float(high), 2),
            "a_lower": round(float(np.mean(diffs < 0)), 3),
            "n": n, "seed": seed}


def boot_cer_text(boot):
    """부트스트랩 근거 한 구절: 95% 구간 -9.12~-6.40%p(0 밖)"""
    side = "0을 품음" if boot["low"] <= 0 <= boot["high"] else "0 밖"
    return f"95% 구간 {boot['low']:+.2f}~{boot['high']:+.2f}%p({side})"


def judge_cer(row, base, boot):
    """CER 판정: 조각 범위 겹침 + 부트스트랩

    CER은 낮을수록 좋다. 구간이 0을 품으면 '흔들림 안'
    """
    from .compare import boot_result, judge

    check = judge(row, base, unit="%")
    check.update(within_result=check["result"], bootstrap=boot,
                 result=boot_result(check["result"], boot))
    return check


def close_limit_cer(width):
    """아슬아슬 문턱(%p): max(기준 범위 폭의 10%, 0.5%p)"""
    return max(0.1 * width, config.CLOSE_FLOOR)


# ---- 틀리면 안 되는 칸(숫자) ------------------------------------------
NUMERALS = set("영공일이삼사오육칠팔구십백천만억조쩜")
PLACE_WORDS = set("십백천만억조쩜")
NOT_NUMBERS = {"조사", "이사", "만일", "일일이"}  # 숫자 글자뿐인 낱말


def number_spans(ref):
    """정답에서 숫자 묶음을 고른다(공개 음성용 규칙)

    숫자 글자로만 된 낱말이 이어진 묶음 가운데 자릿수 글자(십·백·천·
    만·억·조)나 '쩜'이 들어 있고 두 글자 이상인 것. '이'·'일'처럼 한
    글자 낱말만 있는 묶음은 숫자인지 알 수 없어 뺀다
    """
    spans, run = [], []
    for word in ref.split() + [""]:
        if word and set(word) <= NUMERALS and word not in NOT_NUMBERS:
            run.append(word)
            continue
        joined = "".join(run)
        if len(joined) >= 2 and set(joined) & PLACE_WORDS:
            spans.append(joined)
        run = []
    return spans


def field_hits(ref, hyp, spans=None):
    """칸 전체를 맞혔는가. 칸이 없으면 None

    spans(칸 글자 목록)를 주지 않으면 number_spans(ref)로 고른다.
    받아쓴 글을 number 단계로 정규화한 뒤 칸이 그대로 들어 있으면 맞힘
    """
    spans = number_spans(ref) if spans is None else spans
    if not spans:
        return None
    heard = {same_zero(normalize_ko(hyp, level))
             for level in ("basic", "number")}
    for span in spans:
        want = {same_zero(normalize_ko(span, level))
                for level in ("basic", "number")}
        if not any(w in h for w in want for h in heard):
            return False
    return True


def same_zero(text):
    """숫자 0의 두 읽기('영'·'공')를 하나로 맞춘다(칸 비교에서만)"""
    return text.replace("영", "공")


def field_rate(refs, hyps):
    """숫자 칸이 있는 발화 중 칸을 모두 맞힌 수와 전체 수"""
    hits = [field_hits(ref, hyps.get(i, "")) for i, ref in refs.items()]
    hits = [h for h in hits if h is not None]
    return sum(hits), len(hits)


# ---- Whisper(커밋 고정) -----------------------------------------------
def load_whisper(name):
    """받아쓰기 파이프라인(GPU가 있으면 GPU)"""
    import torch
    from transformers import pipeline

    repo, revision = config.STT_MODELS[name]
    device = 0 if torch.cuda.is_available() else -1
    return pipeline("automatic-speech-recognition", model=repo,
                    revision=revision, device=device)


def asr_device(asr):
    """받아쓰기 모델이 도는 장치(GPU 또는 CPU)"""
    device = getattr(asr, "device", None)  # 가짜 모델에는 없다
    return "GPU" if getattr(device, "type", "") == "cuda" else "CPU"


def transcribe(asr, sounds, every=0.2):
    """{id: 16kHz 배열}을 한 발화씩 받아쓴다

    표(id·text·seconds·device). device는 시간을 잰 장치
    """
    rows, step = [], max(1, round(len(sounds) * every))
    where = asr_device(asr)
    for i, (utt_id, y) in enumerate(sounds.items(), 1):
        start = time.perf_counter()
        out = asr({"raw": y, "sampling_rate": RATE},
                  generate_kwargs=config.WHISPER_OPTIONS)
        rows.append({"id": utt_id, "text": out["text"],
                     "seconds": round(time.perf_counter() - start, 3),
                     "device": where})
        if i % step == 0 and i < len(sounds):
            print(f"  받아쓰는 중 {i:,}/{len(sounds):,}")
    return pd.DataFrame(rows).set_index("id")


def stt_path(name):
    return config.SAVED_DIR / STT_DIR / f"{name}.csv"


def save_stt(name, table):
    path = stt_path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path)
    print("저장:", path.relative_to(config.SAVED_DIR.parent))


def load_stt(name):
    """책이 저장한 받아쓰기(시간은 저장 당시 값)"""
    return pd.read_csv(stt_path(name), index_col="id",
                       dtype={"id": str}, keep_default_na=False)


def stt_device(run):
    """받아쓰기 시간을 잰 장치. 장치 칸이 없는 저장본은 CPU"""
    if "device" not in run:
        return "CPU"
    return run["device"].iloc[0]


def keep_stt(name, table):
    """저장본이 없으면 저장하고, 있으면 덮어쓰지 않고 같은지 센다"""
    if not stt_path(name).exists():
        save_stt(name, table)
        return
    saved = load_stt(name)
    same = int((saved["text"] == table["text"]).sum())
    print(f"책의 저장 결과와 같은 받아쓰기: {same:,}/{len(table):,}발화"
          f"(saved/{STT_DIR}/{name}.csv)")


def realtime_factor(seconds, audio_seconds):
    """실시간 배율: 처리 시간 / 음성 길이(1보다 작으면 말보다 빠름)"""
    return float(np.sum(seconds) / np.sum(audio_seconds))


# ---- Gemini 받아쓰기(오디오 입력) --------------------------------------
STT_HEAD = ("한국어 녹음을 들리는 그대로 받아쓰세요. 숫자는 들린 대로 "
            "적고 문장을 다듬지 마세요.")
STT_SCHEMA = {
    "type": "object",
    "properties": {"받아쓰기": {"type": "string"}},
    "required": ["받아쓰기"],
}
CALL_LOG = "ch09-calls.json"  # 9장 호출 수 기록(saved/llm/)


class SpeechCallLimitError(RuntimeError):
    """9장 호출 상한에 닿음"""


@functools.lru_cache(maxsize=1)
def gemini_client(key):
    """클라이언트는 한 번만 만들어 다시 쓴다(호출마다 연결하지 않게)"""
    from google import genai
    from google.genai import types

    options = types.HttpOptions(timeout=config.TIMEOUT_MS)
    return genai.Client(api_key=key, http_options=options)


def call_stt(key, wav):
    """녹음과 글을 함께 보내 JSON {받아쓰기}를 한 번 받는다"""
    from google.genai import types

    setup = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_json_schema=STT_SCHEMA)
    sound = types.Part.from_bytes(data=wav, mime_type="audio/wav")
    return gemini_client(key).models.generate_content(
        model=config.GEMINI_MODEL, contents=[sound, STT_HEAD],
        config=setup)


def parse_text(text):
    """응답 글 → 받아쓴 글. 형식이 틀리면 None(채점에서는 빈 글)"""
    try:
        answer = json.loads(text or "")
    except json.JSONDecodeError:
        return None
    if not isinstance(answer, dict):
        return None
    heard = answer.get("받아쓰기")
    return heard if isinstance(heard, str) else None


def token_usage(response):
    """토큰 수와 그중 오디오 토큰(입력·출력 따로)"""
    usage = usage_of(response)
    if usage is None:
        return None
    usage = {name: value or 0 for name, value in usage.items()}
    meta = response.usage_metadata
    for name, details in (("audio_tokens", meta.prompt_tokens_details),
                          ("audio_out_tokens",
                           meta.candidates_tokens_details)):
        usage[name] = sum(
            d.token_count or 0 for d in (details or [])
            if getattr(d.modality, "value", d.modality) == "AUDIO")
    return usage


def live_stt(key, wav, ids):
    """실제로 한 건 받아쓰게 하고 저장 응답 한 줄로 만든다"""
    start = time.perf_counter()
    response = call_stt(key, wav)
    seconds = round(time.perf_counter() - start, 3)
    utt_id, kind, run = ids
    record = {"id": utt_id, "kind": kind, "run": run,
              "model": config.GEMINI_MODEL,
              "model_version": response.model_version,
              "date": datetime.date.today().isoformat(),
              "tier": config.KEY_TIER or "unknown",
              "prompt_sha": sha(STT_HEAD),
              "audio_sha": hashlib.sha256(wav).hexdigest(),
              "parsed": None, "tries": 1, "seconds": seconds,
              "usage": token_usage(response)}
    heard = parse_text(response.text)
    if heard is None:  # 깨진 답은 앞부분만 남긴다
        record["bad"] = (response.text or "")[:60]
    else:
        record["parsed"] = {"받아쓰기": heard}
    return record


def calls_path():
    return config.SAVED_DIR / "llm" / CALL_LOG


def speech_calls_used():
    """9장에서 지금까지 보낸 횟수(사전 확인 포함, 실패한 요청도 센다)"""
    path = calls_path()
    if not path.exists():
        return config.SPEECH_CALLS_BEFORE
    return json.loads(path.read_text(encoding="utf-8"))["used"]


def count_speech_call():
    """보내기 직전에 한 번 센다. 상한에 닿았으면 보내지 않고 멈춘다"""
    used = speech_calls_used()
    if used >= config.SPEECH_CALL_LIMIT:
        raise SpeechCallLimitError(
            f"호출 상한 {config.SPEECH_CALL_LIMIT:,}번에 닿음(지금까지 "
            f"{used:,}번): 멈추고 저자에게 알림")
    path = calls_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"limit": config.SPEECH_CALL_LIMIT,
              "before": config.SPEECH_CALLS_BEFORE, "used": used + 1}
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")


def save_call(send, waits=3, pause=60):
    """저장 응답을 만들 때: 한도 초과·서버 오류면 쉬고 다시 보낸다"""
    import httpx
    from google.genai import errors

    for wait in range(waits):
        count_speech_call()
        try:
            return send()
        except (errors.APIError, httpx.TimeoutException) as error:
            if not worth_retry(error) or wait == waits - 1:
                raise
            print(f"{type(error).__name__}: {pause}초 쉬고 다시 보냄")
            time.sleep(pause)


def stt_row(item, utt_id, run, source):
    """저장 응답 한 줄 → 결과 표 한 줄(깨진 답은 빈 글 → CER 100%)"""
    parsed = item.get("parsed") or {}
    usage = item.get("usage") or {}
    return {"id": utt_id, "run": run, "source": source,
            "text": parsed.get("받아쓰기", ""), "ok": bool(parsed),
            "input_tokens": usage.get("input_tokens") or 0,
            "audio_tokens": usage.get("audio_tokens") or 0,
            "output_tokens": (usage.get("output_tokens") or 0)
            + (usage.get("thoughts_tokens") or 0),
            "seconds": item.get("seconds", 0.0)}


def llm_transcribe(ids, cache="ch09-stt", runs=1, live=0, save=False,
                   sound=None, kind="zero"):
    """발화마다 Gemini 받아쓰기를 표로 돌려준다

    키가 없으면 저장 응답만 읽는다(음성이 없어도 됨). 키가 있고 live>0
    이면 1회차 앞 live건만 실제로 묻는다(저장하지 않음). save=True면
    저장 응답이 없는 건만 물어 파일에 더한다(저자이 만들 때만).
    실제로 물을 때는 sound(id → 16kHz 배열)가 필요하다
    """
    import httpx
    from google.genai import errors

    saved = read_cache(cache)
    key = find_key() if (live or save) else None
    if not saved and not key:
        raise FileNotFoundError(f"저장 응답 파일 없음: {cache_path(cache)}")
    rows, called = [], 0
    for run in range(1, runs + 1):
        for i, utt_id in enumerate(ids):
            id_run = (utt_id, kind, run)
            item, source = saved.get(id_run), "저장"
            if key and not save and run == 1 and i < live:
                try:
                    item = live_stt(key, wav_bytes(sound(utt_id)), id_run)
                    source, called = "실제", called + 1
                except (errors.APIError, httpx.TimeoutException) as error:
                    # 한도 초과(429)·서버 오류면 멈추지 않고 저장 응답으로
                    if not worth_retry(error):
                        raise
                    print(f"{fallback_reason(error)}로 남은 건은 "
                          "저장 응답 사용")
                    key = None
            elif item is None and key and save:
                wav = wav_bytes(sound(utt_id))
                item = save_call(lambda: live_stt(key, wav, id_run))
                append_cache(cache, item)
                saved[id_run] = item
                source, called = "실제", called + 1
            if item is None:
                raise FileNotFoundError(
                    f"저장 응답 없음: {cache_path(cache).name} "
                    f"id={utt_id} {run}회")
            if item["prompt_sha"] != sha(STT_HEAD):
                print(f"주의: 보낸 글이 저장 응답과 다름(id={utt_id})")
            rows.append(stt_row(item, utt_id, run, source))
    table = pd.DataFrame(rows)
    print(source_line(table, saved, called))
    return table


def source_line(table, saved, called):
    """결과 출처 한 줄: 실제 호출 수, 저장 응답 실행일·모델, 형식 깨짐"""
    stored = int((table["source"] == "저장").sum())
    dates = sorted({item["date"] for item in saved.values()})
    when = f"{dates[0]}~{dates[-1]}" if len(dates) > 1 else "".join(dates)
    line = f"실제 호출 {called}건 · 저장 응답 {stored:,}건"
    if stored:
        line += f"({when}, {config.GEMINI_MODEL})"
    return line + f" · 형식 깨짐 {int((~table['ok']).sum())}건"


def run_texts(answers, run):
    """한 회차의 받아쓰기 {id: 글}"""
    part = answers[answers["run"] == run]
    return part.set_index("id")["text"]


# ---- 합성 음성(TTS) --------------------------------------------------
def load_supertonic():
    """Supertonic 3(처음 한 번 약 404MB 받음)과 목소리 스타일"""
    from supertonic import TTS

    tts = TTS(model=config.SUPERTONIC_MODEL)
    return tts, tts.get_voice_style(config.SUPERTONIC_VOICE)


def synth_supertonic(lines, tts=None, seed=config.SEED):
    """{번호: 문장} → {번호: (배열, 표본화율)}, 문장마다 합성 초

    Supertonic은 NumPy 전역 난수로 잡음을 만들어, 문장마다 seed를
    고정해야 부를 때마다 같은 소리가 난다
    """
    if tts is None:
        tts = load_supertonic()
    model, voice = tts
    sounds, seconds = {}, {}
    for i, (line_id, text) in enumerate(lines.items()):
        np.random.seed(seed + i)
        start = time.perf_counter()
        wav, _ = model.synthesize(text, voice_style=voice, lang="ko")
        seconds[line_id] = round(time.perf_counter() - start, 3)
        sounds[line_id] = (np.asarray(wav, dtype=np.float32).ravel(),
                           model.sample_rate)
    return sounds, seconds


def call_tts(key, text):
    """Gemini TTS로 한 문장을 합성한다(응답은 24kHz WAV)"""
    from google.genai import types

    voice = types.VoiceConfig(prebuilt_voice_config=types.
                              PrebuiltVoiceConfig(
                                  voice_name=config.TTS_VOICE))
    setup = types.GenerateContentConfig(
        response_modalities=["AUDIO"],
        speech_config=types.SpeechConfig(voice_config=voice))
    return gemini_client(key).models.generate_content(
        model=config.TTS_MODEL, contents=text, config=setup)


def live_tts(key, line_id, text):
    """한 문장 합성 → (WAV 내용, 기록 한 줄). 소리는 기록에 넣지 않음"""
    start = time.perf_counter()
    response = call_tts(key, text)
    seconds = round(time.perf_counter() - start, 3)
    part = response.candidates[0].content.parts[0].inline_data
    record = {"id": line_id, "model": config.TTS_MODEL,
              "model_version": response.model_version,
              "voice": config.TTS_VOICE, "mime": part.mime_type,
              "date": datetime.date.today().isoformat(),
              "text_sha": sha(text),
              "audio_sha": hashlib.sha256(part.data).hexdigest(),
              "seconds": seconds, "usage": token_usage(response)}
    return part.data, record


def tts_folder():
    return config.SAVED_DIR / TTS_DIR


def sound_file(model, line_id):
    """저장한 합성 음성 파일(FLAC: 소리 그대로, WAV보다 작음)"""
    return tts_folder() / f"{model}-{line_id}.flac"


def save_sound(model, line_id, y, rate):
    import soundfile as sf

    path = sound_file(model, line_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, y, rate, format="FLAC", subtype="PCM_16")
    return path


def read_sounds(model, lines=None):
    """저장한 합성 음성 {번호: (배열, 표본화율)}"""
    import soundfile as sf

    lines = lines or config.ARS_LINES
    sounds = {}
    for line_id in lines:
        y, rate = sf.read(sound_file(model, line_id), dtype="float32")
        sounds[line_id] = (y, rate)
    return sounds


def play(y, rate):
    """노트북이면 재생 단추를 보여 준다(코랩 밖에서는 한 줄 안내)"""
    try:
        from IPython.display import Audio, display
    except ImportError:
        print("(재생 단추는 노트북에서 보임)")
        return
    display(Audio(y, rate=rate))


def tts_log_path():
    return tts_folder() / "synth.jsonl"


def read_tts_log():
    """합성 기록(모델·문장 번호·합성 초·토큰). 소리 없음"""
    lines = tts_log_path().read_text(encoding="utf-8").splitlines()
    return pd.DataFrame([json.loads(line) for line in lines if line])


def write_tts_log(records):
    path = tts_log_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n"
                   for r in records)
    path.write_text(text, encoding="utf-8")


def back_transcribe(asr, sounds):
    """합성 음성을 16kHz로 바꿔 받아쓴다(되돌려 받아쓰기)"""
    ready = {line_id: to_16k(y, rate)
             for line_id, (y, rate) in sounds.items()}
    return transcribe(asr, ready, every=2)["text"]


def tts_cost(usage, prices):
    """Gemini TTS 한 문장 요금(달러): 글 입력 + 오디오 출력"""
    tokens_out = usage["output_tokens"] + usage.get("thoughts_tokens", 0)
    return (usage["input_tokens"] * prices["input"]
            + tokens_out * prices["output"]) / 1_000_000


# ---- 청취 평가·작가 녹음(오면 채운다) -------------------------------
LISTEN_MODELS = ("supertonic", "gemini")


def listen_order(seed=42):
    """청취용 12개의 순서(모델 이름을 가리고 섞음): [(모델, 번호)]"""
    pairs = [(m, i) for m in LISTEN_MODELS for i in config.ARS_LINES]
    order = np.random.default_rng(seed).permutation(len(pairs))
    return [pairs[k] for k in order]


def listen_table(path=None):
    """저자 청취 점수 → 모델마다 평균. 파일이 없으면 '청취 대기'

    파일 열: 평가자·파일(1~12)·자연스러움(1~5)·알아듣기(1~5)
    """
    path = path or config.SAVED_DIR / LISTEN_FILE
    if not Path(path).exists():
        print(f"청취 대기: {Path(path).name}이 아직 없습니다"
              "(저자 2명 × 12개)")
        return None
    scores = pd.read_csv(path)
    order = listen_order()
    scores["모델"] = [order[n - 1][0] for n in scores["파일"]]
    table = scores.groupby("모델")[["자연스러움", "알아듣기"]].mean()
    print(f"청취 평가: 평가자 {scores['평가자'].nunique()}명 · "
          f"{len(scores):,}개 점수(1~5점, 모델 이름을 가리고 들음)")
    return table.round(2)


def listen_verdict(score):
    """두 점수(자연스러움·알아듣기) 평균이 모두 문턱 이상이면 들려줄 만함"""
    passed = min(score["자연스러움"], score["알아듣기"]) >= config.LISTEN_PASS
    return "들려줄 만함" if passed else "고쳐서 다시"


def read_script():
    """작가 녹음 대본 {번호: 표기}(saved/ch09-script.csv)"""
    table = pd.read_csv(config.SAVED_DIR / SCRIPT_FILE, dtype=str)
    return dict(zip(table["번호"], table["표기"]))


def recording_files(folder):
    """recordings/script-NN.wav 목록 {번호: 경로}. 없으면 빈 사전"""
    folder = Path(folder)
    if not folder.is_dir():
        return {}
    return {p.stem.split("-")[-1]: p
            for p in sorted(folder.glob("script-*.wav"))}


def score_recordings(asr_by_name, folder="recordings"):
    """작가 녹음이 있으면 모델마다 CER·칸 맞힘. 없으면 '녹음 대기'"""
    files = recording_files(folder)
    if not files:
        print(f"녹음 대기: {folder}/script-01.wav … 아직 없습니다"
              "(작가 녹음이 오면 이 셀이 채점합니다)")
        return None
    script = read_script()
    refs = pd.Series({i: script[i] for i in files})
    sounds = {i: load_utt(p) for i, p in files.items()}
    rows = []
    for name, asr in asr_by_name.items():
        hyps = transcribe(asr, sounds, every=2)["text"]
        hits = [field_hits(refs[i], hyps[i],
                           [config.SCRIPT_FIELDS[i]])
                for i in refs.index if i in config.SCRIPT_FIELDS]
        rows.append({"방법": name, "발화": len(refs),
                     **{f"CER {lv}": round(total_cer(
                         cer_table(refs, hyps, lv)), 2)
                        for lv in config.CER_LEVELS},
                     "칸 맞힘": f"{sum(hits)}/{len(hits)}"})
    return pd.DataFrame(rows)


# ---- 비교표·비용 -----------------------------------------------------
def run_cers(answers, refs, level):
    """Gemini 회차마다 CER(%)과 가운데 회차 번호"""
    cers = {run: total_cer(cer_table(refs, run_texts(answers, run),
                                     level))
            for run in sorted(answers["run"].unique())}
    middle = sorted(cers, key=cers.get)[len(cers) // 2]
    return cers, middle


def level_rows(name, refs, hyps, parts):
    """한 방법의 단계별 CER과 화자 조각 범위(그림 ①·비교표 재료)"""
    rows = []
    for level in config.CER_LEVELS:
        table = cer_table(refs, hyps, level)
        cers = part_cers(table, parts)
        rows.append({"방법": name, "단계": level,
                     "CER": total_cer(table),
                     "low": min(cers), "high": max(cers)})
    return rows


def per_minute(seconds, audio_seconds):
    """음성 1분을 처리하는 데 걸린 초"""
    return 60 * realtime_factor(seconds, audio_seconds)


def month_minutes():
    """한 달 통화 분(하루 통화 수 × 평균 분 × 30일, 책의 가정)"""
    return config.CALLS_PER_DAY * config.CALL_MINUTES * 30


STT_COLUMNS = ["방법", "CER 정규화 전(%)", "CER 정규화 후(%)",
               "흔들림 범위(%)", "숫자 칸 맞힘",
               "1분 음성당 처리 시간", "돈(1분당 / 한 달)", "판정"]


def stt_table(rows, show_table=True):
    """4부 뒤쪽 받아쓰기 비교표(8열). 재지 않은 칸은 '대기'·'-'"""
    from .report import show

    lines = []
    for row in rows:
        span = "-"
        if row.get("low") is not None:
            span = f"{row['low']:.1f}~{row['high']:.1f}"
        lines.append([row["name"], row.get("raw", "대기"),
                      row.get("cer", "대기"), span,
                      row.get("fields", "대기"), row.get("time", "-"),
                      row.get("fee", "-"), row.get("verdict", "-")])
    table = pd.DataFrame(lines, columns=STT_COLUMNS)
    if show_table:
        show(table)
    return table


TTS_COLUMNS = ["모델", "되돌려 받아쓰기 CER(%)",
               "청취(자연스러움 / 알아듣기)", "1문장 합성 시간",
               "요금(6문장)", "라이선스 조건"]


def tts_table(rows, show_table=True):
    """합성 음성 비교표(6열)"""
    from .report import show

    table = pd.DataFrame([[r["name"], r["cer"], r["listen"], r["time"],
                           r["fee"], r["license"]] for r in rows],
                         columns=TTS_COLUMNS)
    if show_table:
        show(table)
    return table


def back_path():
    return tts_folder() / "back.csv"


def keep_back(table):
    """되돌려 받아쓰기 결과: 없으면 저장, 있으면 같은지 센다"""
    path = back_path()
    if not path.exists():
        table.to_csv(path, index=False)
        print("저장:", path.relative_to(config.SAVED_DIR.parent))
        return
    saved = pd.read_csv(path, dtype={"id": str})
    same = int((saved["text"].to_numpy()
                == table["text"].to_numpy()).sum())
    print(f"책의 저장 결과와 같은 되돌려 받아쓰기: {same}/{len(table)}"
          "문장")


def read_back():
    """책이 저장한 되돌려 받아쓰기(whisper-small)"""
    return pd.read_csv(back_path(), dtype={"id": str})
