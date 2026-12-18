"""Gemini 호출과 저장 응답

저장 응답 JSON(saved/<cache_key>.json)의 칸:
  status  "ok" 또는 "placeholder"(아직 실제 호출 전)
  prompt  보낸 프롬프트
  model   요청한 모델 이름(config.GEMINI_MODEL)
  model_version  응답에 찍힌 모델 버전
  date    실행일(YYYY-MM-DD)
  tier    키 등급 "paid" / "free" / "unknown" / "placeholder"
  text    응답 글(응답 글이 없으면 저장하지 않는다)
  usage   토큰 수 {input_tokens, output_tokens, thoughts_tokens,
          total_tokens}. 비교표 비용 계산에 쓴다
"""
import datetime
import json
import os
import re

from . import config
from .colab import get_secret

TIER_LABELS = {
    "paid": "유료 키",
    "free": "무료 키",
    "unknown": "키 등급 미기록",
}
SAFE_KEY = re.compile(r"[a-z0-9][a-z0-9-]*")


def find_key():
    """코랩 보안 비밀 → 환경 변수 순으로 키를 찾는다"""
    key = get_secret(config.KEY_NAME)
    if key:
        return key
    key = os.environ.get(config.KEY_NAME)
    if not key and os.environ.get(config.OLD_KEY_NAME):
        print(f"환경 변수 {config.OLD_KEY_NAME}는 읽지 않음: "
              f"이름을 {config.KEY_NAME}로 바꾸기")
    return key or None


def saved_path(cache_key):
    """저장 응답 파일 경로. 이름은 영문 소문자·숫자·하이픈만"""
    if not SAFE_KEY.fullmatch(cache_key):
        raise ValueError(f"cache_key 형식 오류: {cache_key!r}")
    return config.SAVED_DIR / f"{cache_key}.json"


def load_saved(cache_key, prompt, reason):
    """저장 응답을 읽고 출처를 한 줄 출력한다"""
    path = saved_path(cache_key)
    if not path.exists():
        raise FileNotFoundError(f"저장 응답 파일 없음: {path}")
    saved = json.loads(path.read_text(encoding="utf-8"))
    if saved.get("status") == "placeholder":
        print(f"저장 응답 없음: {path.name}은 자리표시(실제 호출 전)")
        return ""
    tier = TIER_LABELS.get(saved.get("tier"), "키 등급 미기록")
    model = model_label(saved["model"], saved.get("model_version"))
    print(f"{reason}({saved['date']}, {model}, {tier})")
    if saved.get("prompt") != prompt:
        print("주의: 프롬프트가 저장 응답과 다름")
    return saved["text"]


def model_label(requested, answered):
    """요청한 모델 → 실제로 답한 모델"""
    if not answered:
        return requested
    return f"{requested} → {answered}"


def call_gemini(key, prompt):
    """generate_content를 한 번 부른다(호출 방식은 여기만 바꾼다)"""
    from google import genai
    from google.genai import types

    # 응답이 멈추면 끝없이 기다리지 않도록 시간 제한을 둔다
    options = types.HttpOptions(timeout=config.TIMEOUT_MS)
    with genai.Client(api_key=key, http_options=options) as client:
        return client.models.generate_content(
            model=config.GEMINI_MODEL, contents=prompt
        )


def stop_reason(response):
    """응답 글이 없을 때 그 이유"""
    if response.candidates:
        reason = response.candidates[0].finish_reason
    else:  # 프롬프트 자체가 막힌 경우
        feedback = response.prompt_feedback
        reason = feedback.block_reason if feedback else None
    return getattr(reason, "value", reason) or "알 수 없음"


def usage_of(response):
    """응답의 토큰 수"""
    meta = response.usage_metadata
    if meta is None:
        return None
    return {
        "input_tokens": meta.prompt_token_count,
        "output_tokens": meta.candidates_token_count,
        "thoughts_tokens": meta.thoughts_token_count,
        "total_tokens": meta.total_token_count,
    }


def save_response(cache_key, prompt, response, today):
    """실제 응답을 저장 응답 파일로 남긴다"""
    record = {
        "status": "ok",
        "prompt": prompt,
        "model": config.GEMINI_MODEL,
        "model_version": response.model_version,
        "date": today,
        "tier": config.KEY_TIER or "unknown",
        "text": response.text,
        "usage": usage_of(response),
    }
    path = saved_path(cache_key)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(record, ensure_ascii=False, indent=2)
    path.write_text(text + "\n", encoding="utf-8")
    print("응답 저장:", path)


def ask(prompt, *, cache_key, save=False):
    """Gemini에 묻는다. 키가 없거나 한도 초과면 저장 응답을 쓴다"""
    from google.genai import errors

    key = find_key()
    if key is None:
        return load_saved(cache_key, prompt, "저장 응답")
    try:
        response = call_gemini(key, prompt)
    except errors.APIError as error:
        if error.code != 429:
            raise
        reason = "한도 초과로 저장 응답 사용"
        return load_saved(cache_key, prompt, reason)
    today = datetime.date.today().isoformat()
    model = model_label(config.GEMINI_MODEL, response.model_version)
    print(f"실제 호출({model}, {today})")
    if response.text is None:
        print(f"응답 글 없음(이유: {stop_reason(response)}), 저장 안 함")
        return ""
    if save:
        save_response(cache_key, prompt, response, today)
    return response.text
