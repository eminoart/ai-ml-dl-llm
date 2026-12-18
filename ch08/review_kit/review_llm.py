"""7장 LLM 리뷰 분류와 API 요금

리뷰 한 건을 Gemini에 보내 JSON(불만·확신도·이유)으로 받는다. 보내기
전 6장 mask로 숫자·영문·주소를 가린다. 저장 응답(saved/llm/<cache>.jsonl)
한 줄의 칸(리뷰 글과 키는 넣지 않는다):
  id      리뷰 행 번호(파일 줄 번호 row)
  kind    "zero"(예시 없음) / "few"(예시 8건), run 반복 번호(1부터)
  model·model_version·date·tier  요청 모델, 답한 모델, 실행일, 키 등급
  prompt_sha  보낸 글 전체의 SHA-256(같은 글을 보냈는지 확인용)
  parsed  {불만, 확신도, 이유}(형식이 깨지면 null), bad 깨진 답 앞 60자
  tries   보낸 횟수(형식이 깨져도 다시 묻지 않으므로 1), seconds 걸린 초
  usage   토큰 수(llm.usage_of와 같은 칸, 사고 토큰이 없으면 0)
"""
import datetime
import json
import time

import numpy as np
import pandas as pd

from . import config
from .classify import append_cache, cache_path, call_json, read_cache, sha
from .llm import find_key, usage_of
from .text import mask
from .vision import worth_retry

HEAD = ("다음 쇼핑몰 리뷰가 고객 불만 리뷰인지 판단하세요. "
        "이유는 30자 이내로.")
SCHEMA = {
    "type": "object",
    "properties": {
        "불만": {"type": "boolean"},
        "확신도": {"type": "number", "minimum": 0, "maximum": 1},
        "이유": {"type": "string", "maxLength": 30},
    },
    "required": ["불만", "확신도", "이유"],
}
SEND_WIDTH = 500  # 보낼 때는 자르지 않는다(리뷰는 140자 이내)
CALL_LOG = "ch07-calls.json"  # 7장 호출 수 기록(saved/llm/)


class CallLimitError(RuntimeError):
    """7장 호출 상한에 닿음"""


def few_examples(train, count=8, seed=config.SEED):
    """few-shot 예시: 학습 세트에서 불만·아님 반반(10~40자, 가릴 것 없는 글)"""
    length = train["text"].str.len()
    plain = train["text"].map(lambda t: mask(t) == t)
    pool = train[(length >= 10) & (length <= 40) & plain]
    half = count // 2
    return pd.concat([
        pool[pool["label"] == side].sample(half, random_state=seed)
        for side in (1, 0)]).sort_index()


def review_prompt(text, examples=None):
    """보낼 글: 할 일 + (few-shot이면 예시) + 가린 리뷰 한 건"""
    parts = [HEAD]
    if examples is not None:
        parts.append("\n예시:")
        for _, row in examples.iterrows():
            answer = json.dumps({"불만": bool(row["label"])},
                                ensure_ascii=False)
            parts.append(f"리뷰: {row['text']}\n답: {answer}")
    parts.append(f"\n리뷰: {mask(text, SEND_WIDTH)}")
    return "\n".join(parts)


def parse_review(text):
    """응답 글을 검사해 dict로. 형식·값이 틀리면 None"""
    try:
        answer = json.loads(text or "")
    except json.JSONDecodeError:
        return None
    if not isinstance(answer, dict):
        return None
    flag, sure = answer.get("불만"), answer.get("확신도")
    reason = answer.get("이유")
    # 스키마를 줘도 값은 직접 확인한다(문서 권고)
    if not isinstance(flag, bool) or isinstance(sure, bool):
        return None
    if not isinstance(sure, (int, float)) or not 0 <= sure <= 1:
        return None
    if not isinstance(reason, str):
        return None
    return {"불만": flag, "확신도": float(sure), "이유": reason}


def review_usage(response):
    """토큰 수. 사고 토큰이 없으면(None) 0으로 적는다"""
    usage = usage_of(response)
    if usage is not None:
        usage = {name: value or 0 for name, value in usage.items()}
    return usage


def live_review(key, prompt, ids):
    """실제로 한 건 묻고 저장 응답 한 줄로 만든다(다시 묻지 않음)"""
    start = time.perf_counter()
    response = call_json(key, prompt, SCHEMA)
    seconds = round(time.perf_counter() - start, 3)
    parsed = parse_review(response.text)
    row_id, kind, run = ids
    record = {"id": row_id, "kind": kind, "run": run,
              "model": config.GEMINI_MODEL,
              "model_version": response.model_version,
              "date": datetime.date.today().isoformat(),
              "tier": config.KEY_TIER or "unknown",
              "prompt_sha": sha(prompt), "parsed": parsed,
              "tries": 1, "seconds": seconds,
              "usage": review_usage(response)}
    if parsed is None:  # 깨진 답은 앞부분만 가려서 남긴다
        record["bad"] = mask(response.text or "", 60)
    return record


def calls_path():
    return config.SAVED_DIR / "llm" / CALL_LOG


def calls_used():
    """7장에서 지금까지 보낸 횟수(사전 확인 포함, 실패한 요청도 센다)"""
    path = calls_path()
    if not path.exists():
        return config.LLM_CALLS_BEFORE
    return json.loads(path.read_text(encoding="utf-8"))["used"]


def count_call():
    """보내기 직전에 한 번 센다. 상한에 닿았으면 보내지 않고 멈춘다"""
    used = calls_used()
    if used >= config.LLM_CALL_LIMIT:
        raise CallLimitError(
            f"호출 상한 {config.LLM_CALL_LIMIT:,}번에 닿음(지금까지 "
            f"{used:,}번): 멈추고 저자에게 알림")
    path = calls_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"limit": config.LLM_CALL_LIMIT,
              "before": config.LLM_CALLS_BEFORE, "used": used + 1}
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")


def save_review(key, prompt, ids, waits=5, pause=60):
    """저장 응답을 만들 때: 한도 초과·서버 오류면 pause초 쉬고 다시 묻는다"""
    import httpx
    from google.genai import errors

    for wait in range(waits):
        count_call()
        try:
            return live_review(key, prompt, ids)
        except (errors.APIError, httpx.TimeoutException) as error:
            if not worth_retry(error) or wait == waits - 1:
                raise
            print(f"{type(error).__name__}: {pause}초 쉬고 다시 물음")
            time.sleep(pause)


def answer_row(item, row_id, run, source):
    """저장 응답 한 줄 → 결과 표 한 줄(형식이 깨지면 불만 0으로 친다)"""
    parsed = item.get("parsed") or {}
    usage = item.get("usage") or {}
    return {
        "id": row_id, "run": run, "source": source,
        # 깨진 답은 '올리지 않음'(불만 아님)으로 채점한다
        "pred": int(parsed.get("불만", False)),
        "sure": parsed.get("확신도", np.nan),
        "reason": parsed.get("이유"), "ok": bool(parsed),
        "input_tokens": usage.get("input_tokens") or 0,
        "output_tokens": (usage.get("output_tokens") or 0)
        + (usage.get("thoughts_tokens") or 0),
        "seconds": item.get("seconds", 0.0),
        "tries": item.get("tries", 1),
    }


def llm_reviews(texts, examples=None, cache="ch07-test", runs=1, live=0,
                save=False):
    """리뷰마다 Gemini 답(불만·확신도·이유)을 표로 돌려준다

    texts는 리뷰 글 Series(index = 행 번호 row). examples를 주면
    few-shot, 없으면 zero-shot. 키가 있으면 앞의 live건만 실제로 묻고
    (저장하지 않음), 나머지는 저장 응답을 읽는다. save=True면 저장 응답이
    없는 건만 실제로 물어 파일에 더한다(저자이 저장 응답을 만들 때만)
    """
    kind = "zero" if examples is None else "few"
    saved = read_cache(cache)
    key = find_key() if (live or save) else None
    if not saved and not key:
        raise FileNotFoundError(f"저장 응답 파일 없음: {cache_path(cache)}")
    rows, called = [], 0
    for run in range(1, runs + 1):
        for i, (row_id, text) in enumerate(texts.items()):
            prompt = review_prompt(text, examples)
            ids = (int(row_id), kind, run)
            item, source = saved.get(ids), "저장"
            if key and not save and run == 1 and i < live:
                item = live_review(key, prompt, ids)
                source, called = "실제", called + 1
            elif item is None and key and save:
                item = save_review(key, prompt, ids)
                append_cache(cache, item)
                saved[ids] = item
                source, called = "실제", called + 1
            if item is None:
                raise FileNotFoundError(
                    f"저장 응답 없음: {cache_path(cache).name} "
                    f"id={row_id} {kind} {run}회")
            if source == "저장" and item["prompt_sha"] != sha(prompt):
                print(f"주의: 보낸 글이 저장 응답과 다름(id={row_id})")
            rows.append(answer_row(item, ids[0], run, source))
    table = pd.DataFrame(rows)
    print(source_line(table, saved, called))
    return table


def source_line(table, saved, called):
    """결과 출처 한 줄: 실제 호출 수, 저장 응답 실행일·모델, 형식 깨짐"""
    stored = int((table["source"] == "저장").sum())
    dates = sorted({item["date"] for item in saved.values()})
    when = f"{dates[0]}~{dates[-1]}" if len(dates) > 1 else "".join(dates)
    line = f"실제 호출 {called}건 · 저장 응답 {stored}건"
    if stored:
        line += f"({when}, {config.GEMINI_MODEL})"
    return line + f" · 형식 깨짐 {int((~table['ok']).sum())}건"


def api_cost(tokens_in, tokens_out, price="표준"):
    """토큰 수 → 달러(100만 토큰당 단가 config.API_PRICES[price])"""
    unit = config.API_PRICES[price]
    return (tokens_in * unit["input"]
            + tokens_out * unit["output"]) / 1_000_000


def won(dollars, rate=None):
    """달러 → 원(config.WON_PER_DOLLAR, 기준일 config.RATE_DATE)"""
    rate = config.WON_PER_DOLLAR if rate is None else rate
    return round(dollars * rate)


def run_scores(answers, y_by_row, cost_fn):
    """회차마다 1,000건당 가정 비용·재현율·정밀도·형식 깨짐·호출 초

    y_by_row는 행 번호 → 정답 Series, cost_fn(y, pred)는 1,000건당 비용
    """
    rows = []
    for run, part in answers.groupby("run"):
        y = y_by_row.loc[part["id"]].to_numpy()
        pred = part["pred"].to_numpy()
        hit = int(((y == 1) & (pred == 1)).sum())
        rows.append({"회차": run, "가정 비용": cost_fn(y, pred),
                     "재현율": hit / max(int(y.sum()), 1),
                     "정밀도": hit / max(int(pred.sum()), 1),
                     "형식 깨짐": int((~part["ok"]).sum()),
                     "호출 초": round(part["seconds"].sum())})
    return pd.DataFrame(rows)


def pick_kind(costs):
    """검증 표본 가정 비용이 더 낮은 방식. 같으면 zero(보내는 글이 짧다)

    costs는 {"zero": 원, "few": 원}
    """
    return "few" if costs["few"] < costs["zero"] else "zero"


SURE_BINS = (0, 0.9, 1.0, 1.01)  # 확신도 구간 경계(마지막은 1.0만)
SURE_LABELS = ("0.9 미만", "0.9~1.0 미만", "1.0")


def sure_table(answers, y_by_row, bins=SURE_BINS, labels=SURE_LABELS):
    """LLM이 답에 붙인 확신도 구간마다 답 수·평균 확신도·맞힌 비율

    형식이 깨진 답은 확신도가 없어 뺀다
    """
    part = answers[answers["ok"]].copy()
    part["맞음"] = part["pred"].to_numpy() == y_by_row.loc[
        part["id"]].to_numpy()
    part["구간"] = pd.cut(part["sure"], bins, right=False, labels=labels)
    return part.groupby("구간", observed=False).agg(**{
        "답 수": ("맞음", "size"), "평균 확신도": ("sure", "mean"),
        "맞힌 비율": ("맞음", "mean")}).reset_index()
