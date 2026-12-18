# c16_verdict
from review_kit import is_win, record_verdict

# 받아쓰기 판정: 큰 모델(제미나이)이 작은 전용 모델을 넘어서는가
cers = {name: main.loc[name, "CER"] for name in hyps}
if is_win(llm_vs_small):
    word = "흔들림 범위를 넘어 이겨 씁니다"
    cost = (f"음성 1분당 {llm_minute:.1f}초·약 {won(fee_minute):,}원, "
            f"한 달 약 {won(fee_month):,}원")
elif is_win(small_check):
    word = "필요 없습니다(작은 전용 모델 whisper-small로 충분)"
    cost = (f"whisper-small은 음성 1분당 {cpu_minute[small_name]:.0f}초"
            "(CPU)·API 요금 0원(서버 비용 별도)")
else:
    word = "이겼다고 할 수 없습니다"
    cost = f"제미나이는 음성 1분당 약 {won(fee_minute):,}원"
fields = {name: field_rate(refs, h) for name, h in hyps.items()}
# 숫자 칸: small이 제미나이 세 회차 범위 안이면 숫자 칸으로는 못 가름
llm_low, llm_high = min(llm_hits), max(llm_hits)
inside = ("안" if llm_low <= fields[small_name][0] <= llm_high
          else "밖")
stt_line = (
    "공개 낭독 음성 기준, 상담 통화 받아쓰기에 큰 모델(제미나이)은 "
    f"{word}. 정규화 후 CER "
    + " · ".join(f"{n} {v:.1f}%" for n, v in cers.items())
    + f"(제미나이 − small {boot_cer_text(boots['llm_small'])}), "
    "숫자 칸 " + " · ".join(f"{n} {h}/{t}" for n, (h, t)
                          in fields.items())
    + f"(제미나이 세 회차 {llm_low}~{llm_high}, small은 그 범위 "
    f"{inside}), {cost}.")
# 합성 음성 판정: 글자(되돌려 받아쓰기)와 사람 귀(청취 평가)
tts_heard = ("되돌려 받아쓰기 CER Supertonic 3 "
             f"{heard_ok['supertonic']:.1f}% · 제미나이 TTS "
             f"{heard_ok['gemini']:.1f}%")
if listening is None:
    tts_line = (f"ARS 안내 합성 음성은 {tts_heard}로 글자는 맞게 나옵니다. "
                "들려줘도 되는지는 저자 2명의 청취 평가(대기)를 본 뒤 "
                "정합니다. 들려줄 때는 AI 음성임을 알립니다.")
else:
    # 두 점수 평균이 모두 4점 이상인 모델만 '들려줄 만함'
    scored = " · ".join(f"{tts_names[m]} {listen_text(m)}"
                        for m in listening.index)
    tts_line = (f"ARS 안내 합성 음성은 {tts_heard}이고, 청취(저자 2명, "
                f"자연스러움 / 알아듣기) {scored}입니다. 두 점수 평균이 "
                "모두 4점 이상일 때만 들려주고, 들려줄 때는 AI 음성임을 "
                "알립니다.")
verdict = f"{stt_line} {tts_line}"
print(verdict)
gain = cers[config.STT_BASE] - cers[small_name]
interview = (
    "받아쓰기는 글자보다 틀리면 안 되는 칸을, 합성 음성은 숫자보다 사람 "
    "귀를 먼저 봅니다. 공개 낭독 음성 457문장에서 같은 계열 작은 모델을"
    f" 키우자 글자 오류율이 {gain:.1f}%p 줄었고, 큰 모델(제미나이)은 "
    f"{word.split('(')[0]}. 합성 음성은 다시 받아써 글자를 확인했고, "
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
                "table": tts.to_dict(orient="records")}],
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
