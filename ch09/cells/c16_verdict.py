# c16_verdict
from review_kit import is_win, record_verdict
from review_kit.compare import verdict_lines


def cer_said(check, than):
    """글자 오류(CER)가 줄었는지를 쉬운 말로(규칙 표기는 괄호에만)"""
    if is_win(check):
        return f"{than}보다 글자 오류를 흔들림 범위를 넘어 줄였습니다"
    if check["result"] == "흔들림 안":
        return (f"{than}보다 글자 오류를 줄였다고 할 수 없습니다"
                "(규칙 표기 '흔들림 안')")
    return f"{than}보다 글자 오류가 흔들림 범위를 넘어 많습니다"


def stt_parts(checks, cers, fields, llm_hits, costs, waiting):
    """받아쓰기 세 마디(본 차이 / 고른 방법 / 다시 볼 조건)"""
    small_check, llm_vs_small = checks
    boot = llm_vs_small["bootstrap"]
    small_hit, total = fields["whisper-small"]
    low, high = min(llm_hits), max(llm_hits)
    digits = ("가를 수 없습니다" if low <= small_hit <= high
              else "갈립니다")
    seen = ("정규화 후 CER은 "
            + " · ".join(f"{n} {v:.1f}%" for n, v in cers.items())
            + f"입니다. whisper-small은 {cer_said(small_check, 'tiny')}"
            f". 제미나이는 {cer_said(llm_vs_small, 'small')}(95% 구간 "
            f"{boot['low']:+.2f}~{boot['high']:+.2f}%p). 숫자 칸 맞힘은 "
            f"제미나이 세 회차 {low}~{high}/{total}, small "
            f"{small_hit}/{total}로 {digits}.")
    if is_win(llm_vs_small):
        pick = f"공개 낭독 음성 기준으로는 제미나이입니다({costs})."
    elif is_win(small_check):
        pick = "whisper-small입니다(API 요금 0원, 서버 비용 별도)."
    else:
        pick = "whisper-tiny입니다."
    if waiting:  # 작가 녹음(실제 말투) 결과가 아직 없음
        pick += " 실제 통화 받아쓰기는 승인 보류입니다(작가 녹음 대기)."
    revisit = ("기존 전화망은 4,000Hz 아래 소리만 전해, 동의받은 실제 "
               "통화 몇백 건으로 다시 채점합니다.")
    return seen, pick, revisit


def tts_parts(heard_ok, scored):
    """합성 음성 세 마디. scored는 청취 점수 글(대기면 None)"""
    seen = ("되돌려 받아쓰기 CER은 Supertonic 3 "
            f"{heard_ok['supertonic']:.1f}% · 제미나이 TTS "
            f"{heard_ok['gemini']:.1f}%로 글자는 맞게 나옵니다.")
    if scored is None:
        pick = "들려줄지는 승인 보류입니다(저자 2명 청취 평가 대기)."
    else:
        seen += (f" 청취(저자 2명, 자연스러움 / 알아듣기)는 {scored}"
                 "입니다.")
        pick = "두 점수 평균이 모두 4점 이상인 모델만 들려줍니다."
    revisit = ("안내 음성도 전화 음질(8kHz)로 바꿔 들어 보고 정합니다. "
               "들려줄 때는 AI 음성임을 알립니다.")
    return seen, pick, revisit


# 받아쓰기 판정: 큰 모델(제미나이)이 작은 전용 모델을 넘어서는가
cers = {name: main.loc[name, "CER"] for name in hyps}
fields = {name: field_rate(refs, h) for name, h in hyps.items()}
llm_low, llm_high = min(llm_hits), max(llm_hits)  # 제미나이 세 회차
if is_win(llm_vs_small):
    word = "그보다도 글자 오류가 적었습니다"
elif is_win(small_check):
    word = "필요 없었습니다(작은 전용 모델 whisper-small로 충분)"
else:
    word = "이겼다고 할 수 없었습니다"
hold = ""
if recorded is None:  # 작가 녹음이 오기 전
    hold = " 실제 통화 받아쓰기는 녹음으로 다시 재기 전까지 보류합니다."
costs = (f"음성 1분당 {llm_minute:.1f}초·약 {won(fee_minute):,}원, "
         f"한 달 약 {won(fee_month):,}원")
stt_three = stt_parts((small_check, llm_vs_small), cers, fields,
                      llm_hits, costs, recorded is None)
# 합성 음성 판정: 글자(되돌려 받아쓰기)와 사람 귀(청취 평가)
scored = None
if listening is not None:
    # 두 점수 평균이 모두 4점 이상인 모델만 '들려줄 만함'
    scored = " · ".join(f"{tts_names[m]} {listen_text(m)}"
                        for m in listening.index)
tts_three = tts_parts(heard_ok, scored)
tts_line = verdict_lines(*tts_three)
revisit = stt_three[2]  # 맨 위 칸은 받아쓰기, 합성 음성은 갈래 칸에
verdict = verdict_lines(*(f"받아쓰기: {a} 합성 음성: {b}"
                          for a, b in zip(stt_three, tts_three)))
print(verdict)
gain = cers[config.STT_BASE] - cers[small_name]
interview = (
    "받아쓰기는 글자보다 틀리면 안 되는 칸을, 합성 음성은 숫자보다 사람 "
    "귀를 먼저 봅니다. 공개 낭독 음성 457발화에서 같은 계열 작은 모델을"
    f" 키우자 글자 오류율이 {gain:.1f}%p 줄었고, 큰 모델(제미나이)은 "
    f"{word.split('(')[0]}.{hold} 합성 음성은 다시 받아써 글자를 확인했고, "
    "들려줄지는 사람이 들어 보고 정합니다.")
print("면접 답변:", interview)
record_verdict(
    4, 9, stt, verdict, interview,
    models={name: "@".join(repo) for name, repo
            in config.STT_MODELS.items()}
    | {"LLM": f"{GEMINI_MODEL} zero-shot(오디오 입력)",
       "TTS": f"supertonic-3@724fb5a({config.SUPERTONIC_VOICE}) · "
              f"{config.TTS_MODEL}({config.TTS_VOICE})"},
    task="상담 통화 받아쓰기, ARS 안내를 합성 음성으로 바꾸기",
    data=f"Zeroth-Korean(OpenSLR 40, CC BY 4.0) 테스트 {len(refs):,}"
         "발화(10명, 스마트폰 낭독)",
    checks=[small_check, llm_check, llm_vs_small], stage="뒤쪽",
    scenarios=[{"scenario": "합성 음성(TTS)", "verdict": tts_line,
                "table": tts.to_dict(orient="records"),
                "revisit": tts_three[2], "caveat": None}],
    revisit=revisit,
    assumptions={
        "정규화 후": "띄어쓰기·문장부호 지움(basic), 숫자 읽기 없음",
        "숫자 칸": "정답에 자릿수 글자(십·백·천·만·억·조)나 '쩜'이 든 "
                 "숫자 묶음, 받아쓴 글을 숫자 읽기로 바꿔 칸째 비교",
        "LLM 회차": f"{config.STT_LLM_RUNS}회, 가운데 {middle}회차"
                    f"(숫자 칸 {llm_low}~{llm_high})",
        "단가": f"받아쓰기 입력 $0.30·출력 $2.50(확인 "
              f"{AUDIO_PRICE_DATE}), TTS 입력 $0.50·출력 $9.00"
              f"(2027-01-01부터 두 배, 확인 {config.TTS_PRICE_DATE})",
        "환율": f"{WON_PER_DOLLAR:,}원/달러(한국은행 매매기준율 "
              f"{RATE_DATE})",
        "한 달 통화": f"하루 {CALLS_PER_DAY:,}통 × {CALL_MINUTES}분 × "
                  "30일(책의 가정)",
        "판정 규칙": "화자 5조각 범위 겹침 + 짝지은 부트스트랩 5,000번"
                 "(seed 42, 95% 구간이 0을 품으면 흔들림 안)",
        "청취 판정": f"두 점수 평균 모두 {config.LISTEN_PASS:.0f}점 이상"
                 "이면 들려줄 만함, 아니면 고쳐서 다시",
        "recording": "대기" if recorded is None else "완료",
        "listening": "대기" if listening is None else "완료"},
    packages=("transformers", "torch", "librosa", "supertonic",
              "google-genai"))
print("1~6줄째: 3~8장 판정(저장소 기본값)")
