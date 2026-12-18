"""3장 LLM 분류: 표 한 행을 글로 바꿔 Gemini에 묻고 JSON 답을 받는다

저장 응답(saved/llm/<cache>.jsonl) 한 줄의 칸:
  id      방문 행 번호(표의 index)
  kind    프롬프트 종류 "zero"(예시 없음) / "few"(예시 8건)
  run     반복 번호(1부터)
  model   요청한 모델 이름, model_version 응답에 찍힌 모델 버전
  date    실행일, tier 키 등급
  prompt_sha  보낸 프롬프트의 SHA-256(프롬프트가 같은지 확인용)
  text    응답 원문, parsed 파싱 결과(형식이 깨지면 null)
  tries   보낸 횟수(형식이 깨지면 한 번 더 물음), seconds 걸린 초
  usage   토큰 수(llm.usage_of와 같은 칸, 보낸 횟수만큼 더함)
"""
import datetime
import hashlib
import json
import time

import numpy as np
import pandas as pd

from . import config
from .data import CODE_COLUMNS
from .llm import find_key, usage_of

# 프롬프트 머리에 붙는 열 뜻(UCI 배포처 설명을 줄인 것)
COLUMN_MEANINGS = {
    "Administrative": "관리 페이지(계정 등)를 본 수",
    "Administrative_Duration": "관리 페이지에 머문 시간(초)",
    "Informational": "정보 페이지(안내 등)를 본 수",
    "Informational_Duration": "정보 페이지에 머문 시간(초)",
    "ProductRelated": "상품 페이지를 본 수",
    "ProductRelated_Duration": "상품 페이지에 머문 시간(초)",
    "BounceRates": "본 페이지들의 평균 이탈률(들어와 바로 나간 비율)",
    "ExitRates": "본 페이지들의 평균 종료율(세션 마지막이 된 비율)",
    "SpecialDay": "기념일에 가까운 정도(0~1)",
    "Month": "방문 달",
    "OperatingSystems": "운영체제 코드(크기 없음)",
    "Browser": "브라우저 코드(크기 없음)",
    "Region": "지역 코드(크기 없음)",
    "TrafficType": "유입 경로 코드(크기 없음)",
    "VisitorType": "재방문(Returning_Visitor)·신규(New_Visitor)·기타",
    "Weekend": "주말 방문 여부",
}
TASK = ("쇼핑몰 방문 기록 한 건을 보고, 이 방문에서 구매가 일어날 "
        "확률을 판단해 주세요.")
ANSWER = ("buy_prob에는 구매 확률(0~1), reason에는 판단 이유 한 문장, "
          "top_columns에는 판단에 가장 크게 쓴 열 이름을 3개까지 "
          "적어 주세요.")
LABELS = {True: "구매함", False: "구매 안 함"}


def row_to_text(row):
    """표 한 행을 '열 이름: 값' 줄 목록으로 바꾼다(범주 코드는 '코드 N')"""
    lines = []
    for name, value in row.items():
        if name == "Revenue":
            continue  # 정답 열은 글에 넣지 않는다
        if name in CODE_COLUMNS:
            value = f"코드 {value}"
        elif isinstance(value, float):
            value = f"{value:g}"
        lines.append(f"{name}: {value}")
    return "\n".join(lines)


def answer_schema(columns):
    """응답 JSON 스키마: 확률·이유·근거 열(열 이름 목록 안에서)"""
    return {
        "type": "object",
        "properties": {
            "buy_prob": {"type": "number", "minimum": 0, "maximum": 1},
            "reason": {"type": "string"},
            "top_columns": {
                "type": "array", "maxItems": 3,
                "items": {"type": "string", "enum": list(columns)},
            },
        },
        "required": ["buy_prob", "reason", "top_columns"],
    }


def make_prompt(columns, examples=None):
    """프롬프트 머리: 할 일 + 열 뜻 + (few-shot이면) 결과가 붙은 예시

    examples는 정답 열(Revenue)이 있는 표. 없으면 zero-shot
    """
    meanings = [f"- {name}: {COLUMN_MEANINGS[name]}" for name in columns]
    parts = [TASK, "열의 뜻:", *meanings, ANSWER]
    if examples is not None:
        parts.append(f"참고 예시(실제 결과가 붙은 방문 {len(examples)}건):")
        for _, row in examples.iterrows():
            parts += [row_to_text(row), f"결과: {LABELS[row['Revenue']]}"]
    return "\n".join(parts)


def full_prompt(prompt, text):
    """프롬프트 머리 + 판단할 방문 한 건"""
    return f"{prompt}\n판단할 방문:\n{text}"


def parse_answer(text, columns):
    """응답 글을 검사해 dict로. 형식·값이 틀리면 None"""
    try:
        answer = json.loads(text or "")
    except json.JSONDecodeError:
        return None
    if not isinstance(answer, dict):
        return None
    prob = answer.get("buy_prob")
    tops = answer.get("top_columns")
    # 스키마를 줘도 값은 직접 확인한다(문서 권고)
    if isinstance(prob, bool) or not isinstance(prob, (int, float)):
        return None
    if not 0 <= prob <= 1 or not isinstance(tops, list):
        return None
    if not set(tops) <= set(columns) or len(tops) > 3:
        return None
    return {"buy_prob": float(prob), "reason": str(answer.get("reason")),
            "top_columns": tops}


def call_json(key, text, schema):
    """generate_content를 JSON 응답 형식으로 한 번 부른다"""
    from google import genai
    from google.genai import types

    options = types.HttpOptions(timeout=config.TIMEOUT_MS)
    # 사고 수준(thinking)은 지정하지 않아 모델 기본값을 쓴다(7장
    # 저장 응답의 사고 토큰은 0). 기본값이 바뀌면 출력 토큰·요금도
    # 바뀌므로 실무에서는 사고 수준을 config 한 곳에 고정한다
    setup = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_json_schema=schema)
    with genai.Client(api_key=key, http_options=options) as client:
        return client.models.generate_content(
            model=config.GEMINI_MODEL, contents=text, config=setup)


def add_usage(total, usage):
    """토큰 수 두 개를 칸마다 더한다(None은 0으로)"""
    if usage is None:
        return total
    if total is None:
        return dict(usage)
    return {name: (total.get(name) or 0) + (usage.get(name) or 0)
            for name in usage}


def ask_one(key, text, columns, schema):
    """방문 한 건을 묻는다. 형식이 깨지면 한 번 더 묻는다"""
    record = {"tries": 0, "usage": None, "seconds": 0.0}
    for _ in range(2):
        start = time.perf_counter()
        response = call_json(key, text, schema)
        record["seconds"] += time.perf_counter() - start
        record["tries"] += 1
        record["usage"] = add_usage(record["usage"], usage_of(response))
        record["text"] = response.text
        record["model_version"] = response.model_version
        record["parsed"] = parse_answer(response.text, columns)
        if record["parsed"] is not None:
            break
    record["seconds"] = round(record["seconds"], 3)
    return record


def cache_path(cache):
    """저장 응답 파일 경로(saved/llm/<cache>.jsonl)"""
    return config.SAVED_DIR / "llm" / f"{cache}.jsonl"


def read_cache(cache):
    """저장 응답을 {(id, kind, run): 한 줄} 사전으로 읽는다"""
    path = cache_path(cache)
    if not path.exists():
        return {}
    records = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            item = json.loads(line)
            records[(item["id"], item["kind"], item["run"])] = item
    return records


def append_cache(cache, record):
    """저장 응답 파일 끝에 한 줄을 더한다"""
    path = cache_path(cache)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def result_row(item, row_id, run, source):
    """저장 응답 한 줄 → 결과 표 한 줄"""
    parsed = item.get("parsed") or {}
    usage = item.get("usage") or {}
    return {
        "id": row_id, "run": run, "source": source,
        "buy_prob": parsed.get("buy_prob", np.nan),
        "reason": parsed.get("reason"),
        "top_columns": parsed.get("top_columns"),
        "ok": bool(parsed),
        "input_tokens": usage.get("input_tokens") or 0,
        "output_tokens": (usage.get("output_tokens") or 0)
        + (usage.get("thoughts_tokens") or 0),
        "seconds": item.get("seconds", 0.0),
        "tries": item.get("tries", 1),
    }


def live_record(key, text, columns, schema, row_id, kind, run):
    """실제로 한 건 묻고 저장 응답 형식으로 만든다"""
    record = ask_one(key, text, columns, schema)
    return {"id": row_id, "kind": kind, "run": run,
            "model": config.GEMINI_MODEL,
            "model_version": record.pop("model_version"),
            "date": datetime.date.today().isoformat(),
            "tier": config.KEY_TIER or "unknown",
            "prompt_sha": sha(text), **record}


def over_limit(error):
    """호출 한도 초과(429)인가"""
    return getattr(error, "code", None) == 429


def ask_saving(key, text, columns, schema, ids, waits=5):
    """저장 응답을 만들 때: 한도 초과면 쉬었다가 다시 묻는다"""
    from google.genai import errors

    for wait in range(waits):
        try:
            return live_record(key, text, columns, schema, *ids)
        except errors.APIError as error:
            if not over_limit(error) or wait == waits - 1:
                raise
            print("한도 초과: 60초 쉬고 다시 물음")
            time.sleep(60)


def llm_predict(texts, examples=None, cache="ch03-valid", runs=1,
                live=0, save=False):
    """방문 글마다 Gemini 답(확률·이유·근거 열)을 표로 돌려준다

    texts는 row_to_text 결과(index = 행 번호). examples를 주면
    few-shot, 없으면 zero-shot 프롬프트(make_prompt)로 묻는다.
    키가 있으면 앞의 live건만 실제로 묻고, 나머지는 저장 응답을 읽는다.
    save=True면 저장 응답이 없는 건을 실제로 물어 파일에 더한다
    (저자이 저장 응답을 만들 때만 쓴다)
    """
    from google.genai import errors

    kind = "zero" if examples is None else "few"
    columns = list(COLUMN_MEANINGS)
    prompt = make_prompt(columns, examples)
    schema = answer_schema(columns)
    saved = read_cache(cache)
    key = find_key() if (live or save) else None
    rows, called = [], 0
    for run in range(1, runs + 1):
        for i, (row_id, text) in enumerate(texts.items()):
            ask = full_prompt(prompt, text)
            ids = (int(row_id), kind, run)
            item, source = saved.get(ids), "저장"
            if key and not save and run == 1 and i < live:
                try:
                    item = live_record(key, ask, columns, schema, *ids)
                    source, called = "실제", called + 1
                except errors.APIError as error:
                    if not over_limit(error):
                        raise
                    print("한도 초과로 남은 건은 저장 응답 사용")
                    key = None
            elif item is None and key and save:
                item = ask_saving(key, ask, columns, schema, ids)
                append_cache(cache, item)
                source, called = "실제", called + 1
            if item is None:
                raise FileNotFoundError(
                    f"저장 응답 없음: {cache_path(cache).name} "
                    f"id={row_id} {kind} {run}회")
            if source == "저장" and item["prompt_sha"] != sha(ask):
                print(f"주의: 프롬프트가 저장 응답과 다름(id={row_id})")
            rows.append(result_row(item, ids[0], run, source))
    table = pd.DataFrame(rows)
    print(source_line(table, saved, called))
    return table


def source_line(table, saved, called):
    """결과 출처 한 줄: 실제 호출 수와 저장 응답의 실행일·모델"""
    stored = (table["source"] == "저장").sum()
    dates = sorted({item["date"] for item in saved.values()})
    when = f"{dates[0]}~{dates[-1]}" if len(dates) > 1 else "".join(dates)
    line = f"실제 호출 {called}건 · 저장 응답 {stored}건"
    if stored:
        line += f"({when}, {config.GEMINI_MODEL})"
    bad = (~table["ok"]).sum()
    return line + f" · 형식 깨짐 {bad}건"


def stratified_sample(frame, size, seed=config.SEED, target="Revenue"):
    """정답 비율을 지키며 size건을 뽑는다(행 순서는 원래 표 순서)"""
    share = frame[target].mean()
    buy = round(size * share)
    picked = pd.concat([
        frame[frame[target]].sample(buy, random_state=seed),
        frame[~frame[target]].sample(size - buy, random_state=seed),
    ])
    return frame.loc[frame.index.isin(picked.index)]


def pick_examples(train, count=8, seed=config.SEED, target="Revenue"):
    """few-shot 예시: 학습 세트에서 구매·비구매 반반"""
    half = count // 2
    return pd.concat([
        train[train[target]].sample(half, random_state=seed),
        train[~train[target]].sample(half, random_state=seed),
    ]).sort_index()


def token_cost(table):
    """토큰 수와 공개 단가로 환산한 달러(유료 Standard 단가)"""
    tokens_in = int(table["input_tokens"].sum())
    tokens_out = int(table["output_tokens"].sum())
    dollars = (tokens_in * config.PRICE_INPUT
               + tokens_out * config.PRICE_OUTPUT) / 1_000_000
    return tokens_in, tokens_out, dollars
