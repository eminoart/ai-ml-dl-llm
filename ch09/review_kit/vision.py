"""5장 멀티모달: 웨이퍼 맵 그림을 Gemini에 보여 주고 JSON으로 패턴을 받는다

저장 응답(saved/llm/<cache>.jsonl) 한 줄의 칸(3장 classify와 같은 꼴):
  id      맵 번호(4장 캐시 wm811k-32.npz의 행 번호)
  kind    "zero"(설명만) / "few"(예시 9장) / "few-reversed"(예시 거꾸로)
  run     반복 번호(1부터)
  model   요청한 모델 이름, model_version 응답에 찍힌 모델 버전
  date    실행일, tier 키 등급
  prompt_sha  보낸 글·그림(맵 칸 값)·해상도의 SHA-256
  text    응답 원문, parsed {pattern, reason}(형식이 깨지면 null)
  tries   보낸 횟수(늘 1: 형식이 깨져도 다시 묻지 않고 '틀림'으로 센다)
  seconds 걸린 초
  usage   토큰 수(llm.usage_of 칸 + image_tokens·text_tokens)
보내는 것은 공개 데이터(WM-811K) 맵을 코드로 다시 그린 PNG뿐이다
"""
import datetime
import hashlib
import io
import json
import time

import numpy as np
import pandas as pd

from . import config
from .classify import append_cache, cache_path, read_cache, source_line
from .llm import find_key, usage_of

CLASSES = config.WAFER_CLASSES
# 4장 draw_wafer와 같은 세 색: 흰색 바깥, 연보라 정상 칩, 남색 불량 칩
PALETTE = np.array([[255, 255, 255], [0xD9, 0xD2, 0xF7],
                    [0x3B, 0x2A, 0x8C]], dtype=np.uint8)
# 패턴 9종 풀이(4장 표의 우리말 풀이를 한 줄씩)
PATTERN_NOTES = {
    "none": "뚜렷한 모양 없이 불량 칩이 거의 없음",
    "Center": "불량이 가운데에 뭉침",
    "Donut": "가운데는 비고 그 둘레에 고리 모양으로 불량",
    "Edge-Loc": "가장자리 한쪽에만 불량이 몰림",
    "Edge-Ring": "가장자리를 따라 둥글게 불량",
    "Loc": "가장자리가 아닌 안쪽 한 곳에 덩어리로 불량",
    "Random": "웨이퍼 전체에 흩어진 불량",
    "Scratch": "가늘고 긴 선 모양 불량",
    "Near-full": "거의 모든 칩이 불량",
}
TASK = ("웨이퍼 맵 그림을 보고 불량 패턴을 아래 9가지 중 하나로 "
        "고르세요.\n흰색은 웨이퍼 바깥, 연보라는 정상 칩, 남색은 "
        "불량 칩입니다.")
ANSWER = "reason에는 한국어 한 문장으로 근거를 쓰세요."
SHOTS = "아래는 패턴마다 예시 한 장씩입니다."
ASK = "이제 아래 웨이퍼의 패턴을 고르세요."
SCHEMA = {
    "type": "object",
    "properties": {
        "pattern": {"type": "string", "enum": CLASSES},
        "reason": {"type": "string"},
    },
    "required": ["pattern", "reason"],
}


def wafer_png(wafer_map, px=None):
    """맵(0·1·2) → px×px PNG 바이트. 가장 가까운 칸으로 키운다(보간 없음)"""
    from PIL import Image

    px = px or config.WAFER_PX
    image = Image.fromarray(PALETTE[np.asarray(wafer_map)])
    image = image.resize((px, px), Image.Resampling.NEAREST)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def guide_text(with_examples=False):
    """프롬프트 머리: 할 일 + 패턴 9종 풀이 + 답 쓰는 법"""
    notes = [f"- {name}: {note}" for name, note in PATTERN_NOTES.items()]
    lines = [TASK, *notes, ANSWER]
    if with_examples:
        lines.append(SHOTS)
    return "\n".join(lines)


def wafer_parts(wafer_map, examples=None):
    """보낼 차례: 글 → (예시 이름 + 예시 그림) × n → 글 → 물을 그림

    examples는 [(패턴 이름, 맵), ...]. 없으면 zero-shot(설명만).
    글(str)과 맵(배열)이 섞인 목록을 돌려준다(그림은 보낼 때 PNG로)
    """
    parts = [guide_text(examples is not None)]
    for name, example in examples or []:
        parts += [f"예시: {name}", example]
    return parts + [ASK, wafer_map]


def parts_sha(parts, resolution=None):
    """보낼 글·맵 칸 값·해상도의 지문(저장 응답과 같은 입력인지 확인)"""
    digest = hashlib.sha256(str(resolution).encode("utf-8"))
    for part in parts:
        if isinstance(part, str):
            digest.update(b"T" + part.encode("utf-8"))
        else:
            digest.update(b"M" + np.asarray(part, np.uint8).tobytes())
    return digest.hexdigest()


def to_contents(parts):
    """글은 그대로, 맵은 PNG 그림(Part)으로 바꾼다"""
    from google.genai import types

    return [part if isinstance(part, str) else
            types.Part.from_bytes(data=wafer_png(part),
                                  mime_type="image/png")
            for part in parts]


def parse_wafer(text):
    """응답 글을 검사해 {pattern, reason}으로. 형식·값이 틀리면 None"""
    try:
        answer = json.loads(text or "")
    except json.JSONDecodeError:
        return None
    if not isinstance(answer, dict):
        return None
    pattern, reason = answer.get("pattern"), answer.get("reason")
    # 스키마를 줘도 값은 직접 확인한다(문서 권고)
    if pattern not in CLASSES or not isinstance(reason, str):
        return None
    return {"pattern": pattern, "reason": reason}


def call_wafer(key, contents, resolution=None):
    """generate_content를 JSON 응답 형식으로 한 번 부른다"""
    from google import genai
    from google.genai import types

    options = types.HttpOptions(timeout=config.TIMEOUT_MS)
    extra = {} if resolution is None else {"media_resolution": resolution}
    setup = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_json_schema=SCHEMA, **extra)
    with genai.Client(api_key=key, http_options=options) as client:
        return client.models.generate_content(
            model=config.GEMINI_MODEL, contents=contents, config=setup)


def wafer_usage(response):
    """토큰 수 + 입력 중 그림·글 토큰(응답이 나눠 줄 때만)"""
    usage = usage_of(response)
    if usage is None:
        return None
    details = response.usage_metadata.prompt_tokens_details or []
    for detail in details:
        name = str(getattr(detail.modality, "value", detail.modality))
        if name in ("IMAGE", "TEXT"):
            usage[f"{name.lower()}_tokens"] = detail.token_count
    return usage


def ask_wafer(key, parts, resolution=None):
    """맵 한 장을 한 번 묻는다. 형식이 깨져도 다시 묻지 않는다"""
    start = time.perf_counter()
    response = call_wafer(key, to_contents(parts), resolution)
    return {"tries": 1, "usage": wafer_usage(response),
            "seconds": round(time.perf_counter() - start, 3),
            "text": response.text,
            "model_version": response.model_version,
            "parsed": parse_wafer(response.text)}


def live_wafer(key, parts, ids, resolution=None):
    """실제로 한 장 묻고 저장 응답 형식으로 만든다"""
    record = ask_wafer(key, parts, resolution)
    row_id, kind, run = ids
    return {"id": row_id, "kind": kind, "run": run,
            "model": config.GEMINI_MODEL,
            "model_version": record.pop("model_version"),
            "date": datetime.date.today().isoformat(),
            "tier": config.KEY_TIER or "unknown",
            "prompt_sha": parts_sha(parts, resolution), **record}


def over_limit(error):
    """호출 한도 초과(429)인가"""
    return getattr(error, "code", None) == 429


def worth_retry(error):
    """다시 물어 볼 만한 오류: 한도 초과(429)·서버 오류(5xx)·시간 초과"""
    import httpx

    if isinstance(error, httpx.TimeoutException):
        return True
    code = getattr(error, "code", None)
    return code == 429 or (isinstance(code, int) and code >= 500)


def fallback_reason(error):
    """저장 응답으로 넘어가는 이유 한 마디"""
    if over_limit(error):
        return "한도 초과"
    return f"응답 지연·서버 오류({type(error).__name__})"


def save_wafer(key, parts, ids, resolution=None, waits=5, pause=60):
    """저장 응답을 만들 때: 한도 초과·서버 오류면 pause초 쉬고 다시 묻는다

    waits번 모두 실패하면 그 오류를 그대로 올린다(만드는 스크립트가
    멈추고, 다음에 다시 실행하면 저장된 다음 건부터 이어 간다)
    """
    import httpx
    from google.genai import errors

    for wait in range(waits):
        try:
            return live_wafer(key, parts, ids, resolution)
        except (errors.APIError, httpx.TimeoutException) as error:
            if not worth_retry(error) or wait == waits - 1:
                raise
            reason = ("한도 초과" if over_limit(error)
                      else f"{type(error).__name__}")
            print(f"{reason}: {pause}초 쉬고 다시 물음")
            time.sleep(pause)


def answer_row(item, row_id, run, source):
    """저장 응답 한 줄 → 결과 표 한 줄(형식이 깨지면 pred = -1)"""
    parsed = item.get("parsed") or {}
    usage = item.get("usage") or {}
    pattern = parsed.get("pattern")
    return {
        "id": row_id, "run": run, "source": source,
        "pattern": pattern,
        "pred": CLASSES.index(pattern) if pattern else -1,
        "reason": parsed.get("reason"), "ok": bool(parsed),
        "input_tokens": usage.get("input_tokens") or 0,
        "image_tokens": usage.get("image_tokens") or 0,
        "output_tokens": (usage.get("output_tokens") or 0)
        + (usage.get("thoughts_tokens") or 0),
        "seconds": item.get("seconds", 0.0),
        "tries": item.get("tries", 1),
    }


def wafer_predict(maps, ids, examples=None, kind=None, cache="ch05-test",
                  runs=1, live=0, save=False, resolution=None):
    """맵마다 Gemini 답(패턴·이유)을 표로 돌려준다

    ids는 맵 번호(maps의 행 번호) 목록. examples를 주면 few-shot,
    없으면 zero-shot. kind는 저장 응답의 방식 이름(기본 zero/few).
    키가 있으면 앞의 live장만 실제로 묻고(저장하지 않음), 나머지는
    저장 응답을 읽는다. save=True면 저장 응답이 없는 건만 실제로
    물어 파일에 더한다(저자이 저장 응답을 만들 때만 쓴다)
    """
    import httpx
    from google.genai import errors

    kind = kind or ("zero" if examples is None else "few")
    resolution = resolution or config.WAFER_RESOLUTION
    saved = read_cache(cache)
    key = find_key() if (live or save) else None
    if not saved and not key:
        # 파일이 통째로 없으면 맵 하나하나가 아니라 파일 이름을 알린다
        raise FileNotFoundError(f"저장 응답 파일 없음: {cache_path(cache)}")
    rows, called = [], 0
    for run in range(1, runs + 1):
        for i, row_id in enumerate(ids):
            parts = wafer_parts(maps[row_id], examples)
            key3 = (int(row_id), kind, run)
            item, source = saved.get(key3), "저장"
            if key and not save and run == 1 and i < live:
                try:
                    item = live_wafer(key, parts, key3, resolution)
                    source, called = "실제", called + 1
                except (errors.APIError, httpx.TimeoutException) as error:
                    if not worth_retry(error):
                        raise
                    print(f"{fallback_reason(error)}로 남은 건은 "
                          "저장 응답 사용")
                    key = None
            elif item is None and key and save:
                item = save_wafer(key, parts, key3, resolution)
                append_cache(cache, item)
                source, called = "실제", called + 1
            if item is None:
                raise FileNotFoundError(
                    f"저장 응답 없음: {cache_path(cache).name} "
                    f"id={row_id} {kind} {run}회")
            if (source == "저장"
                    and item["prompt_sha"] != parts_sha(parts, resolution)):
                print(f"주의: 보낸 내용이 저장 응답과 다름(id={row_id})")
            rows.append(answer_row(item, key3[0], run, source))
    table = pd.DataFrame(rows)
    print(source_line(table, saved, called))
    return table


def class_rows(labels, rows, sizes, seed=config.SEED):
    """rows에서 패턴마다 정해진 장 수를 뽑는다(sizes: {패턴 번호: 장 수})

    패턴마다 따로 섞어 앞에서부터 자르므로 장 수를 늘려도 앞서 뽑은
    맵은 그대로 들어 있다. 패턴 순서대로, 패턴 안에서는 번호 순서
    """
    labels, picked = np.asarray(labels), []
    for label, size in sizes.items():
        pool = rows[labels[rows] == label]
        rng = np.random.default_rng([seed, label])
        picked.append(np.sort(rng.permutation(pool)[:size]))
    return np.concatenate(picked).astype(int)


def answer_table(answers):
    """맵 번호 × 회차 예측 표(형식이 깨진 답은 -1)"""
    return answers.pivot(index="id", columns="run", values="pred")


def most_common(answers):
    """맵마다 여러 회차 중 가장 많이 나온 답(셋이 다 다르면 1회차)"""
    table = answer_table(answers)

    def pick(row):
        counts = row.value_counts()
        return counts.index[0] if counts.iloc[0] > 1 else row.iloc[0]

    return table.apply(pick, axis=1).astype(int)


def changed_share(first, second):
    """두 예측에서 답이 바뀐 맵의 비율"""
    return float(np.mean(np.asarray(first) != np.asarray(second)))


def holdout_train(rows, labels, kind, k, seed=config.SEED):
    """학습 행에서 패턴 kind를 빼고 그중 k장만 예시로 되돌린다

    '새 불량' 흉내: kind는 학습 데이터가 (거의) 없는 패턴이 된다
    """
    labels = np.asarray(labels)
    others = rows[labels[rows] != kind]
    shots = class_rows(labels, rows, {kind: k}, seed)
    return np.sort(np.concatenate([others, shots]))


def holdout_scores(model, feats, labels, train_rows, check_rows, kind,
                   shots=(0, 1, 5, 20), seeds=(42, 43, 44)):
    """예시 장수·예시 고르는 seed마다 kind 패턴 재현율과 잘못 보낸 수

    '반복' 칸은 부스팅이 실제로 배운 반복 수(n_iter_, 없으면 None)
    check_rows: 잴 맵(kind 맵 + 다른 맵). 예시 0장은 seed와 상관없어
    한 번만 배운다. 돌려주는 것: 결과 표, 예시 0장일 때 kind 맵 예측
    """
    from sklearn.base import clone

    labels = np.asarray(labels)
    truth = labels[check_rows]
    rows, first = [], None
    for k in shots:
        for seed in (seeds[:1] if k == 0 else seeds):
            fit = holdout_train(train_rows, labels, kind, k, seed)
            part = clone(model).fit(feats.iloc[fit], labels[fit])
            pred = part.predict(feats.iloc[check_rows])
            if k == 0:
                first = pred[truth == kind]
            rows.append({"예시(장)": k, "seed": seed,
                         "재현율": float(np.mean(pred[truth == kind]
                                              == kind)),
                         "잘못 보냄": int(np.sum(pred[truth != kind]
                                             == kind)),
                         "반복": getattr(part, "n_iter_", None)})
    return pd.DataFrame(rows), first


def recall_of(answers, ids, kind):
    """회차마다 ids(모두 kind 맵)를 kind로 맞힌 비율"""
    table = answer_table(answers).loc[ids]
    return (table == kind).mean(axis=0).to_numpy()


def disagreements(labels, preds, ids):
    """세 방법(이상)이 서로 다르게 답한 맵 표

    preds는 {방법 이름: ids 순서의 예측}. 답 종류가 많은 맵부터,
    같으면 패턴 순서·번호 순서. 형식이 깨진 답(-1)도 한 답으로 센다
    """
    table = pd.DataFrame(preds, index=ids)
    table.insert(0, "정답", np.asarray(labels)[ids])
    kinds = table.drop(columns="정답").nunique(axis=1)
    table = table[kinds > 1].assign(답_종류=kinds[kinds > 1])
    table = table.reset_index(names="id")
    return table.sort_values(["답_종류", "정답", "id"],
                             ascending=[False, True, True])


def confused_pairs(labels, preds, ids, top=5):
    """세 방법을 합쳐 많이 틀린 (정답, 예측) 쌍과 장 수"""
    truth = np.asarray(labels)[ids]
    pairs = []
    for pred in preds.values():
        wrong = np.asarray(pred) != truth
        pairs += zip(truth[wrong], np.asarray(pred)[wrong])
    counts = pd.Series(pairs, dtype=object).value_counts().head(top)
    return pd.DataFrame({
        "정답": [CLASSES[a] for a, _ in counts.index],
        "예측": [CLASSES[b] if b >= 0 else "형식 깨짐"
               for _, b in counts.index],
        "장 수(세 방법 합)": counts.to_numpy()})


def label_conflicts(info):
    """줄이기 전 맵 지문이 같은데 라벨이 다른 맵의 번호(4장 실측 14개)"""
    labels_per = info.groupby("digest")["label"].nunique()
    clash = labels_per[labels_per > 1].index
    return np.flatnonzero(info["digest"].isin(clash).to_numpy())


def suspect_labels(labels, preds, ids, conflicts=()):
    """라벨이 의심스러운 맵(확정이 아니라 '의심')

    규칙 ①: 모든 방법이 같은 답을 냈는데 그 답이 라벨과 다름
    규칙 ②: 지문이 같은 맵인데 라벨이 다름(conflicts)
    """
    truth = np.asarray(labels)[ids]
    answers = np.column_stack([np.asarray(p) for p in preds.values()])
    agree = (answers == answers[:, :1]).all(axis=1)
    rule1 = agree & (answers[:, 0] != truth) & (answers[:, 0] >= 0)
    rule2 = np.isin(ids, conflicts)
    same = [pattern_name(a) if ok else "-"
            for a, ok in zip(answers[:, 0], agree)]
    table = pd.DataFrame({"id": ids,
                          "정답": [pattern_name(t) for t in truth],
                          "모두 낸 답": same,
                          "규칙 ①": rule1, "규칙 ②": rule2})
    return table[rule1 | rule2].reset_index(drop=True)


def pattern_name(label):
    """패턴 번호 → 이름(형식이 깨진 답 -1은 '형식 깨짐')"""
    return CLASSES[label] if label >= 0 else "형식 깨짐"


def answer_title(truth, answers):
    """갤러리 제목: 정답 한 줄 + 방법마다 답(짧은 이름)"""
    lines = [f"정답 {pattern_name(truth)}"]
    lines += [f"{name} {pattern_name(int(label))}"
              for name, label in answers.items()]
    return "\n".join(lines)


def new_defect_check(curve, llm_values, llm_k, name, n):
    """새 불량 판정 근거: LLM 3회 범위 대 같은 예시 장수 손 특징

    llm_k: LLM이 본 그 패턴 예시 장수(zero 0장, few 1장). 손 특징은
    예시 고르기 seed마다의 가운데 값을 같은 표본 값으로 쓴다(결정 118)
    """
    from .compare import judge

    same = curve.loc[curve["예시(장)"] == llm_k, "재현율"]
    base = {"low": same.min(), "high": same.max()}
    row = {"name": name, "kind": "LLM", "short": "LLM",
           "low": float(np.min(llm_values)),
           "high": float(np.max(llm_values)),
           "base_same": float(same.median()), "same_n": n,
           "runs": len(llm_values), "count_word": "장"}
    check = judge(row, base, higher_is_better=True, unit="")
    check["shots"] = int(llm_k)
    return check


def catch_up(curve, low):
    """손 특징 범위 위쪽이 LLM 범위 아래쪽(low)에 닿는 가장 적은 예시 장수

    예시를 늘려도 닿지 않으면 None
    """
    top = curve.groupby("예시(장)")["재현율"].max()
    reached = top[top >= low]
    return int(reached.index[0]) if len(reached) else None


def conflict_pair(info, conflicts):
    """규칙 ② 보기 한 쌍: 지문이 같고 라벨이 다른 첫 두 맵의 번호

    그런 맵이 없으면 빈 목록
    """
    if len(conflicts) == 0:
        return []
    digests = info["digest"].to_numpy()
    labels = info["label"].to_numpy()
    group = conflicts[digests[conflicts] == digests[conflicts[0]]]
    other = next(i for i in group if labels[i] != labels[group[0]])
    return [int(group[0]), int(other)]
