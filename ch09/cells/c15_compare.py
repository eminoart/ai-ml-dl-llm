# c15_compare
import datetime
from review_kit import GEMINI_MODEL, save_compare
from review_kit.speech import (boot_cer_text, bootstrap_cer,
                               judge_cer, listen_verdict, read_back,
                               read_tts_log, stt_table, tts_cost,
                               tts_table)

# 받아쓰기 세 방법: 정규화 후 CER, 범위는 화자 2명씩 5조각
main = levels[levels["단계"] == config.CER_MAIN].set_index("방법")
raw = levels[levels["단계"] == "raw"].set_index("방법")
tables = {name: cer_table(refs, h, config.CER_MAIN)
          for name, h in hyps.items()}
small_name = "whisper-small"
no_fee = "API 요금 0원(서버 비용 별도)"  # 서버·GPU 비용은 따로 든다


def method_row(name, kind, time_text, fee_text):
    """비교표 한 줄(판정 칸은 아래에서 채운다)"""
    return {"name": name, "kind": kind, "short": name,
            "raw": f"{raw.loc[name, 'CER']:.1f}",
            "cer": f"{main.loc[name, 'CER']:.1f}",
            "value": main.loc[name, "CER"],
            "low": main.loc[name, "low"],
            "high": main.loc[name, "high"],
            "fields": "{}/{}".format(*field_rate(refs, hyps[name])),
            "time": time_text, "fee": fee_text}


base = method_row(config.STT_BASE, "작은 모델",
                  f"{cpu_minute[config.STT_BASE]:.1f}초(CPU)", no_fee)
base["verdict"] = "4부 뒤쪽 기준"
small = method_row(small_name, "작은 모델",
                   f"{cpu_minute[small_name]:.1f}초(CPU)", no_fee)
llm_row = method_row(llm_name, "LLM", f"{llm_minute:.1f}초(호출)",
                     f"${fee_minute:.5f} / 약 {won(fee_month):,}원")
# 같은 457발화를 짝지어 다시 뽑는다(결정 145, 5,000번, seed 42)
boots = {"small": bootstrap_cer(tables[small_name],
                                tables[config.STT_BASE]),
         "llm": bootstrap_cer(tables[llm_name],
                              tables[config.STT_BASE]),
         "llm_small": bootstrap_cer(tables[llm_name],
                                    tables[small_name])}
small_check = judge_cer(small, base, boots["small"])
llm_check = judge_cer(llm_row, base, boots["llm"])
llm_vs_small = judge_cer(llm_row, small, boots["llm_small"])
small["verdict"] = small_check["result"]
llm_row["verdict"] = (f"{llm_check['result']}(small과는 "
                      f"{llm_vs_small['result']})")
waiting = [{"name": f"작가 녹음 26문장 · {n}", "verdict": "녹음 대기"}
           for n in ("whisper-tiny", "whisper-small", "제미나이")]
stt = stt_table([base, small, llm_row] + waiting)
for key, label in (("small", "whisper-small − tiny"),
                   ("llm", "제미나이 − tiny"),
                   ("llm_small", "제미나이 − small")):
    print(f"{label}: {boot_cer_text(boots[key])}")
# 합성 음성 두 모델
log = read_tts_log()
gem_log = log[log["model"] == config.TTS_MODEL]
fees = {period: sum(tts_cost(u, prices) for u in gem_log["usage"])
        for period, prices in config.TTS_PRICES.items()}
# CER은 책이 저장한 되돌려 받아쓰기로 적고(seed 고정이라 c13과 같은
# 소리), 합성 시간은 c13에서 지금 잰 값을 쓴다
back = read_back()
heard_ok = {}
for m in tts_names:
    saved_text = back[back["model"] == m].set_index("id")["text"]
    table = cer_table(lines, saved_text, config.CER_MAIN)
    heard_ok[m] = total_cer(table)


def listen_text(model):
    if listening is None:
        return "대기"
    score = listening.loc[model]
    return (f"{score['자연스러움']:.1f} / {score['알아듣기']:.1f}"
            f"({listen_verdict(score)})")


tts = tts_table([
    {"name": "Supertonic 3(F1)", "cer": f"{heard_ok['supertonic']:.1f}",
     "listen": listen_text("supertonic"),
     "time": f"{np.median(list(synth_seconds.values())):.2f}초(CPU)",
     "fee": no_fee, "license": "OpenRAIL-M: 기계 생성 밝히기·사칭 금지"},
    {"name": f"제미나이 TTS({config.TTS_VOICE})",
     "cer": f"{heard_ok['gemini']:.1f}",
     "listen": listen_text("gemini"),
     "time": f"{gem_log['seconds'].median():.2f}초(호출)",
     "fee": f"${fees['2026']:.4f}(2027년부터 "
            f"${fees['2027-01-01부터']:.4f})",
     "license": "API 약관(유료 키) · 한 번 합성해 계속 재생"}])
spread = sorted(llm_cers.values())
print(f"n={len(refs):,}(Zeroth 테스트, 10명) · 범위: 화자 2명씩 5조각 · "
      f"제미나이 3회 {spread[0]:.1f}~{spread[-1]:.1f}% · 숫자 칸 "
      f"{min(llm_hits)}~{max(llm_hits)} · 실행 {datetime.date.today()}")
# 받아쓰기·합성 단가를 같은 날 확인했으면 날짜를 한 번만 적는다
checked = "·".join(sorted({AUDIO_PRICE_DATE, config.TTS_PRICE_DATE}))
print("모델: " + " · ".join(f"{n}@{r[1][:7]}" for n, r in
                             config.STT_MODELS.items())
      + f" · {GEMINI_MODEL} · supertonic-3@724fb5a · "
        f"{config.TTS_MODEL} · 단가 확인 {checked} · 환율 "
        f"{WON_PER_DOLLAR:,}원/달러({RATE_DATE})")
print("정규화 후 = 띄어쓰기·문장부호 지움(숫자 읽기는 하지 않음) · 숫자 "
      f"칸 = 정답에 숫자 묶음이 든 {len(has_number)}발화(작가 녹음 칸 "
      "대신)")
print("데이터: Zeroth-Korean(OpenSLR 40, CC BY 4.0) 스마트폰 낭독, 전화 "
      "통화 아님 · 작가 녹음·청취 평가는 오면 채움")
save_compare(stt, "ch09-compare")
save_compare(tts, "ch09-tts")
