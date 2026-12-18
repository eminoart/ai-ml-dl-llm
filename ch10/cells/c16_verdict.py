# c16_verdict
from review_kit import is_win, record_verdict
from review_kit.compare import topic


def borderline(check):
    """이겼어도 대표 회차를 바꾸면 0을 품는가(c15 회차별 참고 줄)"""
    return check is llm_check and any(
        b["low"] <= 0 <= b["high"] for b in run_boots)


def outcome(check):
    """판정 결과를 문장 끝말로"""
    if is_win(check) and borderline(check):
        return ("흔들림 범위를 넘어 쌌지만 경계선입니다(대표 회차를 "
                "바꾸면 흔들림 안)")
    if is_win(check):
        return "흔들림 범위를 넘어 쌉니다"
    if check["result"] == "흔들림 안":
        return "흔들림 범위 안이라 이겼다고 할 수 없습니다"
    return "필요 없습니다(움직임 규칙이 범위를 넘어 더 쌈)"


def cost_text(row):
    return f"{row['cost']:,}원(정답 A·B {row['low']:,}~{row['high']:,}원)"


# 판정(결정 118·145): 무거운 방법이 움직임 규칙을 범위를 넘어 이기는가
missed = {name: found[name]["main"]["missed"] for name in methods}
llm_line = (
    f"물류센터 위험 장면 찾기(합성 창고 영상)에 영상 LLM은 "
    f"{outcome(llm_check)}. 영상 1시간당 가정 비용 움직임 규칙 "
    f"{cost_text(base)} 대 제미나이 {cost_text(llm_row)}, 놓침 "
    f"{missed['움직임 규칙']}/{len(truth)} 대 {missed['제미나이']}/"
    f"{len(truth)}, 층별 다시 뽑기 "
    f"{boot_text(boots['제미나이'])}.")
deep_line = (f"딥러닝(ResNet-18 임베딩 찾기)은 {outcome(deep_check)}. "
             f"{cost_text(deep)}, 놓침 {missed['임베딩 찾기']}/"
             f"{len(truth)}.")
# 이긴 방법에만 API 요금까지 더한 1시간당 총비용(결정 142)
if is_win(llm_check):
    fee_hour = won(fee_minute * 60)
    llm_line += (f" API 요금까지 더하면 1시간당 "
                 f"{llm_row['cost'] + fee_hour:,}원(요금 {fee_hour:,}원).")
# 기준선(결정 E37): 사람이 영상을 전부 보는 것보다 범위를 넘어 싼가
cheap = [name for name, c in all_checks.items() if is_win(c)]
dear = [name for name, c in all_checks.items()
        if c["result"] == "범위를 넘어 높음"]
people = f"사람이 영상을 전부 보는 기준선({everything['cost']:,}원)"
if cheap:
    shares = ", ".join(f"{n} {rows[n]['share']}%" for n in cheap)
    all_line = (f"{people}보다 범위를 넘어 싼 방법은 "
                f"{'·'.join(cheap)}입니다(다시 볼 영상: {shares}).")
else:
    all_line = f"세 방법 모두 {people}보다 싸다고 할 수 없습니다"
    if dear:
        all_line += f"(범위를 넘어 비쌈: {'·'.join(dear)})"
    all_line += "."
verdict = f"{llm_line} {deep_line} {all_line}"
print(verdict)
heavy = [n for n, c in (("임베딩 찾기", deep_check),
                        ("영상 LLM", llm_check)) if is_win(c)]
if heavy:  # 조사 은/는은 마지막 이름을 따른다(LLM은, 찾기는)
    names = "·".join(heavy)
    said = f"{names}{topic(names)} 움직임 규칙보다 범위를 넘어 쌌습니다"
else:
    said = ("임베딩 찾기와 영상 LLM은 움직임 규칙보다 싸다고 할 수 "
            "없었습니다")
if "움직임 규칙" in cheap:
    than_all = "사람이 전부 보는 것보다 쌌고"
elif "움직임 규칙" in dear:
    than_all = "놓친 사건 때문에 사람이 전부 보는 것보다 비쌌고"
else:
    than_all = "사람이 전부 보는 것보다 싸다고 할 수 없었고"
motion_main = found["움직임 규칙"]["main"]
seen_text = (f"({motion_main['seen']}건은 다시 볼 구간에 들어 사람이 봄)"
             if motion_main["seen"] else "")
interview = (
    "장면 찾기는 모델보다 정답 구간을 먼저 정합니다. 정답이 흔들리는 "
    "만큼은 차이로 치지 않습니다. 합성 창고 영상에서 움직임 규칙은 위험 "
    f"장면 {len(truth)}건 중 {motion_main['found']}건을 찾고{seen_text}"
    f" 영상의 {base['share']:.0f}%를 사람이 다시 보게 해 "
    f"{than_all}, {said}. 영상 LLM은 영상 1분에 약 "
    f"{won(fee_minute):,}원이 들고, 실제 카메라에서는 조명 변화부터 "
    "다시 확인해야 합니다.")
print("면접 답변:", interview)
for check in (deep_check, llm_check):
    check["base"] = "움직임 규칙"
llm_check["runs_bootstrap"] = run_boots  # 대표 회차 민감도(참고)
for check in all_checks.values():
    check["base"] = "사람이 전부 봄"
record_verdict(
    5, 10, table, verdict, interview,
    models={"전통": "움직임 규칙(프레임 차이 + 임곗값)",
            "딥러닝": "torchvision resnet18 IMAGENET1K_V1 임베딩 찾기",
            "LLM": f"{GEMINI_MODEL} zero-shot(영상 입력, 1fps)"},
    task="물류센터 카메라 영상에서 위험 장면(지게차·사람 근접, 물건 "
         "떨어짐) 구간 찾기",
    data=f"책의 코드가 만든 합성 창고 영상(결정 166): 예시 "
         f"{len(shown)}편, 채점 {len(tests)}편 {seconds}초",
    checks=[deep_check, llm_check, *all_checks.values()], stage="최종",
    assumptions={
        "영상": "위에서 내려다본 고정 카메라 합성 영상, 조명 변화·빛 "
              "반사·그림자 포함, 각본·seed는 config.VIDEOS",
        "정답": f"영상을 만든 코드가 계산. 근접 = 지게차와 거리 A "
              f"{config.NEAR_GAPS['A']}·B {config.NEAR_GAPS['B']}픽셀 "
              f"이하, 물건 떨어짐 {config.DROP_SECONDS}초",
        "찾음": f"종류가 같고 1초 이상 겹치거나 시작 ±"
              f"{config.MATCH_TOL:.0f}초, 하나는 하나와만. 짝이 없어도 "
              "다시 볼 구간 안에 통째로 든 정답은 놓침 아님(결정 168)",
        "놓침": config.MISS_COST,
        "다시 보기": f"사람이 영상 1시간을 보는 값 "
                 f"{config.REVIEW_HOUR_COST:,}원 × 다시 볼 비율(E37). "
                 f"다시 볼 구간 = 알림 앞뒤 {config.REVIEW_PAD:.0f}초씩 "
                 "넓혀 합친 길이(E41)",
        "움직임 규칙": f"잡음 문턱 {noise}(밝기, 예시 영상에서 "
                   f"{'·'.join(map(str, config.MOTION_NOISES))} 중), "
                   f"{config.MIN_EVENT_SECONDS:.0f}초보다 짧은 구간 "
                   "버림(E7·E40)",
        "임곗값": f"예시 영상에서 1시간당 비용 최소: 움직임 {cut:.3f} · "
               f"임베딩 {cut_e:.4f}",
        "LLM 회차": f"{config.VIDEO_LLM_RUNS}회, 가운데 {llm_middle}회차",
        "단가": f"입력 $0.30(영상 같음)·출력 $2.50(100만 토큰당), 확인 "
              f"{VIDEO_PRICE_DATE}",
        "환율": f"{WON_PER_DOLLAR:,}원/달러(한국은행 매매기준율 "
              f"{RATE_DATE})",
        "한 달 영상": f"카메라 {config.CAMERAS}대 × 하루 "
                  f"{config.CAMERA_HOURS}시간 × {config.MONTH_DAYS}일"
                  "(책의 가정)",
        "판정 규칙": "정답 A·B(LLM은 × 3회) 범위 겹침 + 층을 나눈 "
                 "부트스트랩 5,000번(정답 사건은 짝지어, 다시 볼 구간은 "
                 "방법마다, 기준선은 고정, seed 42, 95% 구간이 0을 "
                 "품으면 흔들림 안). 움직임 규칙과, 사람이 전부 보는 "
                 "기준선과 각각 견줌"},
    packages=("opencv-python-headless", "torch", "torchvision",
              "google-genai"))
print("1~7줄째: 3~9장 판정(저장소 기본값)")
