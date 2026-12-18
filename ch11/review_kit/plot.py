"""한글 그래프 설정과 확인용 그래프"""
from importlib import metadata

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import font_manager
from matplotlib.ticker import MaxNLocator

KOREAN_FONT = "NanumGothic"
FONT_PACKAGE = "koreanize-matplotlib"


def use_korean_font():
    """나눔고딕으로 한글이 보이게 한다"""
    try:
        import koreanize_matplotlib  # noqa: F401  가져올 때 글꼴을 등록한다
    except ImportError as error:
        print(f"{FONT_PACKAGE} 불러오기 실패({error}): 글꼴 직접 등록")
        add_font_files()

    # 다시 불러도 적용되도록 직접 한 번 더 설정한다
    matplotlib.rcParams["font.family"] = KOREAN_FONT
    matplotlib.rcParams["axes.unicode_minus"] = False


def add_font_files():
    """설치된 패키지 안의 나눔 글꼴 파일을 matplotlib에 등록한다"""
    try:
        files = metadata.files(FONT_PACKAGE) or []
    except metadata.PackageNotFoundError:
        files = []
    fonts = [f.locate() for f in files if f.suffix == ".ttf"]
    if not fonts:
        raise RuntimeError(
            f"한글 글꼴 없음: 준비 셀을 다시 실행해 {FONT_PACKAGE} 설치"
        )
    for path in fonts:
        font_manager.fontManager.addfont(str(path))


def iris_counts():
    """붓꽃 150송이의 품종별 개수"""
    from sklearn.datasets import load_iris

    iris = load_iris()
    species = pd.Series(iris.target_names[iris.target], name="품종")
    return species.value_counts().sort_index()


def korean_test_chart():
    """한글 제목이 있는 막대그래프를 그린다"""
    use_korean_font()
    iris_counts().plot.bar(title="붓꽃 품종별 개수", rot=0)
    plt.ylabel("개수")
    plt.show()


def corr_heatmap(frame, title="상관 히트맵"):
    """숫자 열끼리의 상관계수를 색으로 보여 준다(-1 파랑 ~ 1 빨강)"""
    corr = frame.corr(numeric_only=True)
    size = len(corr)
    fig, ax = plt.subplots(figsize=(9, 8))
    image = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(size), corr.columns, rotation=90)
    ax.set_yticks(range(size), corr.columns)
    for i in range(size):
        for j in range(size):
            ax.text(j, i, f"{corr.iat[i, j]:.1f}", ha="center",
                    va="center", fontsize=7)
    fig.colorbar(image, ax=ax)
    ax.set_title(title)
    fig.tight_layout()
    plt.show()
    return corr


def threshold_plot(table, cut):
    """임곗값에 따른 정밀도·재현율(왼쪽 축)과 가정 비용(오른쪽 축)"""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(table["임곗값"], table["정밀도"], marker="o", label="정밀도")
    ax.plot(table["임곗값"], table["재현율"], marker="s", label="재현율")
    ax.set_xlabel("임곗값(이 확률 이상이면 쿠폰을 보냄)")
    ax.set_ylim(0, 1.05)
    cost = ax.twinx()  # 같은 가로축에 세로축을 하나 더 둔다
    won = table["가정 비용(원)"] / 10_000
    cost.plot(table["임곗값"], won, color="gray", linestyle="--",
              label="가정 비용")
    cost.set_ylabel("가정 비용(만 원)")
    ax.axvline(cut, color="black", linewidth=0.8)
    lines = ax.get_lines()[:2] + cost.get_lines()
    ax.legend(lines, [line.get_label() for line in lines],
              loc="center right")
    ax.set_title(f"검증 세트에서 고른 임곗값 {cut:.2f}")
    fig.tight_layout()
    plt.show()


def depth_plot(table, depth, name="검증"):
    """트리 깊이별 PR-AUC(학습·검증)와 검증 세트 가정 비용"""
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4))
    left.plot(table["깊이"], table["학습 PR-AUC"], marker="o",
              label="학습 세트")
    left.plot(table["깊이"], table[f"{name} PR-AUC"], marker="s",
              label=f"{name} 세트")
    left.set_xlabel("트리 깊이")
    left.set_ylabel("PR-AUC")
    left.legend()
    won = table["가정 비용(원)"] / 10_000
    right.plot(table["깊이"], won, marker="s", color="gray")
    right.set_xlabel("트리 깊이")
    right.set_ylabel(f"{name} 세트 가정 비용(만 원)")
    for ax in (left, right):
        ax.axvline(depth, color="black", linewidth=0.8)
    fig.suptitle(f"검증 세트로 고른 깊이 {depth}")
    fig.tight_layout()
    plt.show()


def importance_plot(left, right, left_title, right_title, error=None):
    """열마다 중요도 두 가지를 같은 순서로 나란히(왼쪽 값 큰 순)"""
    order = left.sort_values().index
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.5), sharey=True)
    axes[0].barh(order, left[order], xerr=None if error is None
                 else error[order], color="#7a5af5")
    axes[1].barh(order, right[order], color="gray")
    for ax, title in zip(axes, (left_title, right_title)):
        ax.set_title(title, fontsize=11)
        ax.axvline(0, color="black", linewidth=0.8)
    fig.tight_layout()
    plt.show()


def loss_plot(histories, ylim=(0.2, 0.8)):
    """에폭별 학습·검증 손실. histories는 {이름: 손실 표}

    ylim은 세로축 범위(3장은 0.2~0.8). 위로 벗어난 0에폭은 제목에 적는다
    """
    fig, ax = plt.subplots(figsize=(8, 4.5))
    # 흑백 인쇄에서도 갈리게 둘째 모델 선에는 네모 표시를 단다
    styles = ({"color": "#7a5af5"},
              {"color": "gray", "marker": "s", "markersize": 4,
               "markevery": 5})
    for (name, table), style in zip(histories.items(), styles):
        ax.plot(table["에폭"], table["학습 손실"], linestyle="--",
                label=f"{name} · 학습", **style)
        ax.plot(table["에폭"], table["검증 손실"],
                label=f"{name} · 검증", **style)
    ax.set_xlabel("에폭(학습 세트를 한 바퀴 돈 횟수)")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, steps=[1, 2, 5, 10]))
    ax.set_ylabel("손실(낮을수록 정답에 가까움)")
    ax.set_ylim(*ylim)
    # 세로축 밖으로 나간 0에폭 손실은 제목에 숫자로 적는다
    over = [f"{name} {table.loc[0, '검증 손실']:.2f}"
            for name, table in histories.items()
            if table.loc[0, "검증 손실"] > ylim[1]]
    if over:
        ax.set_title("0에폭 검증 손실(그림 위로 벗어남): " + ", ".join(over),
                     fontsize=10)
    ax.legend()
    fig.tight_layout()
    plt.show()


def bar_plot(values, title, error=None, xlabel=""):
    """값 하나짜리 가로 막대(큰 값이 위). error는 막대 끝 검은 선"""
    order = values.sort_values().index
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.barh(order, values[order], color="#7a5af5",
            xerr=None if error is None else error[order])
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel(xlabel)
    ax.set_title(title, fontsize=11)
    fig.tight_layout()
    plt.show()


def confusion_plot(y, pred, names, title=""):
    """혼동행렬: 실제 패턴(행)마다 어느 패턴으로 예측했나의 비율

    대각선이 패턴마다의 재현율이다. 돌려주는 것: 비율 표
    """
    from sklearn.metrics import confusion_matrix

    share = confusion_matrix(y, pred, labels=range(len(names)),
                             normalize="true")
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    ax.imshow(share, cmap="Purples", vmin=0, vmax=1)
    ax.set_xticks(range(len(names)), names, rotation=45, ha="right")
    ax.set_yticks(range(len(names)), names)
    for i in range(len(names)):
        for j in range(len(names)):
            color = "white" if share[i, j] > 0.6 else "black"
            ax.text(j, i, f"{share[i, j]:.2f}", ha="center",
                    va="center", fontsize=8, color=color)
    ax.set_xlabel("예측한 패턴")
    ax.set_ylabel("실제 패턴")
    ax.set_title(title, fontsize=11)
    fig.tight_layout()
    plt.show()
    return pd.DataFrame(share, index=names, columns=names)


# 5장: 새 불량 예시 장수 차트, 2부 최종 비교 막대
def shots_plot(curve, llm_lines, kind, n):
    """예시 장수마다 손 특징 재현율(점·범위)과 LLM(가로선·띠)

    curve는 holdout_scores 표, llm_lines는 {이름: (가운데, 낮음, 높음)}
    """
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    span = curve.groupby("예시(장)")["재현율"].agg(["min", "median", "max"])
    places = range(len(span))
    ax.errorbar(places, span["median"],
                yerr=[span["median"] - span["min"],
                      span["max"] - span["median"]],
                fmt="o-", color="#7a5af5", capsize=4,
                label="손 특징(예시 고르기 seed 3번 범위)")
    for (name, (mid, low, high)), color in zip(llm_lines.items(),
                                               ("#3b2a8c", "gray")):
        ax.axhline(mid, color=color, linestyle="--", label=name)
        if high > low:
            ax.axhspan(low, high, color=color, alpha=0.15)
    ax.set_xticks(places, [f"{k}장" for k in span.index])
    ax.set_xlabel(f"손 특징 모델이 학습에서 본 {kind} 예시")
    ax.set_ylabel(f"{kind} 재현율(같은 {n}장)")
    ax.set_ylim(-0.03, 1.03)
    ax.legend(fontsize=9, loc="upper left")
    ax.set_title(f"새 불량 흉내: {kind}를 학습에서 뺐을 때", fontsize=11)
    fig.tight_layout()
    plt.show()


def recall_plot(names, values, lows, highs, title):
    """방법마다 재현율 막대 + 흔들림 범위(검은 선) + 값 글자"""
    fig, ax = plt.subplots(figsize=(8, 0.55 * len(names) + 1.4))
    places = range(len(names))[::-1]
    ax.barh(places, values, color="#b9a8f7")
    for y, value, low, high in zip(places, values, lows, highs):
        if low is not None:  # 범위가 막대 끝을 품지 않을 수도 있다
            ax.plot([low, high], [y, y], color="black", linewidth=1.2)
            ax.plot([low, high], [y, y], "|", color="black",
                    markersize=10)
        span = "" if low is None else f" ({low:.3f}~{high:.3f})"
        ax.text(1.02, y, f"{value:.3f}{span}", va="center", fontsize=9)
    ax.set_yticks(list(places), names, fontsize=9)
    ax.set_xlim(0, 1.6)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("결함 8종 평균 재현율(높을수록 좋음, 검은 선은 흔들림 범위)")
    ax.set_title(title, fontsize=11)
    fig.tight_layout()
    plt.show()


# 6장: 리뷰 점검 그림, 단어별 기여 막대
def review_plot(df):
    """별점별 리뷰 수(왼쪽)와 글자 수 분포(오른쪽, 불만/아님 따로)"""
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.8))
    stars = df["star"].value_counts().reindex(range(1, 6), fill_value=0)
    colors = ["#7a5af5" if s <= 2 else "#cfc4fb" for s in stars.index]
    left.bar([f"{s}점" for s in stars.index], stars / 1000, color=colors)
    for x, count in enumerate(stars):
        left.text(x, count / 1000, f"{count:,}", ha="center",
                  va="bottom", fontsize=9)
    left.set_ylabel("리뷰 수(천 건)")
    left.set_title("별점별 리뷰 수(진한 색이 불만 1~2점)", fontsize=11)
    length = df["text"].str.len()
    bins = range(0, int(length.max()) + 6, 5)
    for label, name, color in ((1, "불만", "#7a5af5"),
                               (0, "불만 아님", "#9e9e9e")):
        right.hist(length[df["label"] == label], bins=bins, alpha=0.55,
                   color=color, label=name)
    right.set_xlabel("글자 수(공백 포함)")
    right.set_ylabel("리뷰 수")
    right.legend()
    right.set_title("글자 수 분포", fontsize=11)
    fig.tight_layout()
    plt.show()


def contrib_plot(values, title, xlabel="단어별 기여(계수)"):
    """말마다 기여 가로 막대. 양수(불만 쪽)는 보라, 음수는 회색

    values는 말을 이름으로 한 Series(위에서부터 그린다)
    """
    values = values[::-1]
    fig, ax = plt.subplots(figsize=(7, 0.32 * len(values) + 1.3))
    colors = ["#7a5af5" if v > 0 else "#9e9e9e" for v in values]
    ax.barh(range(len(values)), values, color=colors)
    ax.set_yticks(range(len(values)), values.index, fontsize=9)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel(xlabel + " · 오른쪽이 불만 쪽")
    ax.set_title(title, fontsize=11)
    fig.tight_layout()
    plt.show()


# 7장: 학습 곡선, LLM 확신도, 오염 막대
def steps_plot(curves, title):
    """고친 횟수마다 평균 학습 손실. curves는 {이름: 학습 곡선 표}"""
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for (name, table), color in zip(curves.items(),
                                    ("#7a5af5", "#9e9e9e")):
        ax.plot(table["고친 횟수"], table["학습 손실"], color=color,
                marker="o", markersize=3, label=name)
    ax.axhline(0.693, color="black", linewidth=0.8, linestyle=":",
               label="0.693: 반반으로 찍을 때의 손실")
    ax.set_xlabel("고친 횟수(리뷰 16건씩)")
    ax.set_ylabel("평균 학습 손실(낮을수록 정답에 가까움)")
    ax.set_title(title, fontsize=11)
    ax.legend()
    fig.tight_layout()
    plt.show()


def sure_plot(table, title):
    """확신도 구간마다 답 수(막대 아래 글자)와 맞힌 비율(막대)

    table은 '구간'·'답 수'·'평균 확신도'·'맞힌 비율' 칸이 있는 표
    """
    fig, ax = plt.subplots(figsize=(7, 3.8))
    places = range(len(table))
    ax.bar(places, table["맞힌 비율"], color="#b9a8f7",
           label="실제로 맞힌 비율")
    ax.plot(places, table["평균 확신도"], "o", color="black",
            label="LLM이 말한 확신도(평균)")
    for x, count in enumerate(table["답 수"]):
        ax.text(x, 0.03, f"답 {count:,}건", ha="center", fontsize=9)
    ax.set_xticks(list(places), table["구간"])
    ax.set_ylim(0, 1.3)
    ax.set_xlabel("LLM이 답에 붙인 확신도 구간")
    ax.set_ylabel("비율")
    ax.set_title(title, fontsize=11)
    ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    plt.show()


def contam_plot(values, title, note=""):
    """1,000건당 가정 비용 막대(오염 장면). values는 {이름: 원}

    note는 막대 아래에 붙일 한 줄(따로 표시할 점수 등)
    """
    names = list(values)[::-1]
    won = [values[n] / 10_000 for n in names]
    fig, ax = plt.subplots(figsize=(8, 0.6 * len(names) + 1.6))
    ax.barh(range(len(names)), won, color="#b9a8f7")
    for y, value in enumerate(won):
        ax.text(value * 1.02, y, f"{value * 10_000:,.0f}원",
                va="center", fontsize=9)
    ax.set_yticks(range(len(names)), names, fontsize=9)
    ax.set_xlim(0, max(won) * 1.3)
    ax.set_xlabel("리뷰 1,000건당 가정 비용(만 원, 낮을수록 좋음)"
                  + (f"\n{note}" if note else ""))
    ax.set_title(title, fontsize=11)
    fig.tight_layout()
    plt.show()


# 8장: 소리 그림, 거절 임곗값 곡선
def sound_plot(pictures, title):
    """녹음마다 위에 파형, 아래에 멜 스펙트로그램(왼쪽부터 차례로)

    pictures는 audio.picture_data 결과 목록(파형은 10ms마다 최저·최고)
    """
    import numpy as np

    fig, axes = plt.subplots(2, len(pictures), figsize=(9, 5.2),
                             sharex=True)
    # 두 녹음을 같은 눈금으로(가장 큰 소리의 1.2배까지)
    top_y = 1.2 * max(max(abs(v) for v in p["low"] + p["high"])
                      for p in pictures)
    for col, pic in enumerate(pictures):
        top, bottom = axes[0, col], axes[1, col]
        steps = np.arange(len(pic["low"])) / 100  # 10ms = 0.01초
        top.fill_between(steps, pic["low"], pic["high"], color="#7a5af5",
                         linewidth=0)
        top.set_ylim(-top_y, top_y)
        top.set_title(f"'{pic['label']}' 녹음", fontsize=11)
        mel = np.array(pic["mel_db"])
        shown = bottom.imshow(mel, origin="lower", aspect="auto",
                              cmap="magma", extent=(0, 1, 0, len(mel)))
        bottom.set_xlabel("시간(초)")
    axes[0, 0].set_ylabel("파형(소리 크기)")
    axes[1, 0].set_ylabel("멜 칸(아래가 낮은 소리)")
    fig.colorbar(shown, ax=axes[1, :], label="dB(가장 큰 칸 = 0)")
    fig.suptitle(title, fontsize=11)
    plt.show()


def reject_plot(curves, picks, title):
    """거절 임곗값마다 1,000건당 가정 비용(왼쪽)과 넘김 비율(오른쪽)

    curves는 {방법: reject_table 표}, picks는 {방법: 고른 임곗값}
    """
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4))
    # 흑백 인쇄에서도 갈리게 방법마다 선 모양·점 모양을 달리한다
    looks = (("#7a5af5", "-", "o"), ("#2a9d8f", "--", "s"),
             ("#e76f51", "-.", "^"), ("#9e9e9e", ":", "D"))
    for (name, table), (color, line, mark) in zip(curves.items(), looks):
        # 고른 임곗값이 있는 행에만 점을 찍는다
        at = [int((table["임곗값"] == picks[name]).to_numpy().argmax())]
        style = {"color": color, "linestyle": line, "marker": mark,
                 "markevery": at}
        left.plot(table["임곗값"], table["가정 비용"] / 10_000,
                  label=name, **style)
        right.plot(table["임곗값"], table["넘김 비율"], **style)
    left.axhline(50, color="black", linewidth=0.8, linestyle=":",
                 label="모두 상담원에게 넘김(지금 운영)")
    left.set_ylabel("1,000건당 가정 비용(만 원, 낮을수록 좋음)")
    right.set_ylabel("상담원에게 넘긴 비율")
    for ax in (left, right):
        ax.set_xlabel("거절 임곗값(확신이 이보다 낮으면 넘김)")
    # 범례는 빈 곳이 많은 오른쪽 그림 왼쪽 위에 둘을 함께 적는다
    right.legend(*left.get_legend_handles_labels(), loc="upper left",
                 fontsize=8)
    fig.suptitle(title + "\n(점은 검증 세트에서 고른 임곗값)",
                 fontsize=11)
    fig.tight_layout()
    plt.show()


# 9장: 정규화 단계별 CER, 틀린 글자 대조, 합성 음성 멜 스펙트로그램
LEVEL_NAMES = {"raw": "정규화 전", "basic": "띄어쓰기·문장부호 지움",
               "number": "+ 숫자를 한글로 읽기"}


def cer_plot(table, title):
    """방법마다 정규화 단계별 CER 막대(검은 선은 화자 5조각 범위)

    table 열: 방법·단계·CER·low·high(범위가 없으면 NaN)
    """
    import numpy as np

    methods = list(dict.fromkeys(table["방법"]))
    levels = list(dict.fromkeys(table["단계"]))
    colors = ("#d9d2f7", "#9b84f7", "#5b3fd6")
    width = 0.8 / len(levels)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for k, (level, color) in enumerate(zip(levels, colors)):
        part = table[table["단계"] == level].set_index("방법")
        places = np.arange(len(methods)) + (k - 1) * width
        values = part.loc[methods, "CER"].to_numpy()
        ax.bar(places, values, width, color=color,
               label=LEVEL_NAMES.get(level, level))
        for x, method, value in zip(places, methods, values):
            low, high = part.loc[method, ["low", "high"]]
            if not np.isnan(low):
                ax.plot([x, x], [low, high], color="black", lw=1)
            ax.text(x, value + 0.6, f"{value:.1f}", ha="center",
                    fontsize=8)
    ax.set_xticks(range(len(methods)), methods)
    ax.set_ylabel("글자 오류율 CER(%, 낮을수록 좋음)")
    ax.legend(fontsize=8, loc="upper right")
    ax.set_title(title, fontsize=11)
    fig.tight_layout()
    plt.show()


def diff_plot(pairs_by_name, title):
    """정답과 받아쓴 글을 글자 칸으로 맞춰 틀린 글자에 색을 칠한다

    pairs_by_name은 {방법: speech.align 결과}. 바꿔 씀은 진한 빨강,
    끼어듦은 빗금 친 주황, 빠짐은 옅은 회색 칸('·')
    """
    # 흑백 인쇄에서도 갈리게 명도를 벌리고 끼어듦에는 빗금을 친다
    looks = {"S": ("#e06666", ""), "I": ("#fde3c4", "///"),
             "D": ("#dddddd", "")}
    width = max(len(p) for p in pairs_by_name.values())
    fig, ax = plt.subplots(figsize=(min(0.3 * width + 1.6, 13),
                                    0.75 * len(pairs_by_name) + 1.0))
    for row, (name, pairs) in enumerate(pairs_by_name.items()):
        y = -row * 2.2
        ax.text(-0.6, y + 0.5, "정답", ha="right", va="center",
                fontsize=8, color="#777777")
        ax.text(-0.6, y - 0.5, name, ha="right", va="center", fontsize=9)
        for x, (kind, r, h) in enumerate(pairs):
            if kind != "=":
                fill, hatch = looks[kind]
                ax.add_patch(plt.Rectangle((x - 0.5, y - 1), 1, 1,
                                           facecolor=fill, hatch=hatch,
                                           edgecolor="#c0661a", lw=0))
            ax.text(x, y + 0.5, r or "·", ha="center", va="center",
                    fontsize=9, color="#777777")
            ax.text(x, y - 0.5, h or "·", ha="center", va="center",
                    fontsize=9)
    ax.set_xlim(-0.6, width)
    ax.set_ylim(-2.2 * len(pairs_by_name) + 0.8, 1.3)
    ax.axis("off")
    ax.set_title(title, fontsize=11, loc="left")
    plt.show()


def tts_mel_plot(sounds_by_name, title):
    """같은 문장을 두 모델로 합성한 소리의 멜 스펙트로그램(16kHz로)"""
    import numpy as np

    from .audio import mel_image

    fig, axes = plt.subplots(len(sounds_by_name), 1, figsize=(9, 5),
                             sharex=True)
    for ax, (name, y) in zip(axes, sounds_by_name.items()):
        mel = mel_image(np.asarray(y))
        seconds = len(y) / 16_000
        shown = ax.imshow(mel, origin="lower", aspect="auto",
                          cmap="magma", extent=(0, seconds, 0, len(mel)))
        ax.set_ylabel("멜 칸")
        ax.set_title(name, fontsize=10, loc="left")
    axes[-1].set_xlabel("시간(초)")
    fig.colorbar(shown, ax=list(axes), label="dB(가장 큰 칸 = 0)")
    fig.suptitle(title, fontsize=11)
    plt.show()


# 10장 영상 그림
SPAN_COLORS = {"정답": "#5b3fd6", "방법": "#9b84f7"}


def frame_strip(frames, times, spans, title):
    """1초 간격 프레임을 한 줄로. 정답 구간 안 프레임은 빨간 테두리"""
    fig, axes = plt.subplots(1, len(frames), figsize=(1.6 * len(frames),
                                                       1.9))
    for ax, image, t in zip(axes, frames, times):
        ax.imshow(image)
        ax.set_xticks([])
        ax.set_yticks([])
        danger = any(a <= t < b for a, b in spans)
        ax.set_title(f"{t:.0f}초" + (" 위험" if danger else ""),
                     fontsize=9, color="#c0392b" if danger else "black")
        for side in ax.spines.values():
            side.set_color("#c0392b" if danger else "#cccccc")
            side.set_linewidth(3 if danger else 1)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    plt.show()


def light_shade(ax, lights):
    """조명이 바뀐 구간을 회색 빗금으로"""
    for n, (_, a, b) in enumerate(lights):
        ax.axvspan(a, b, color="#bbbbbb", alpha=0.35, hatch="//",
                   lw=0, label="조명 변화" if n == 0 else None)


def timeline_plot(lanes, seconds, title, lights=()):
    """영상 하나의 시간축: 줄마다 정답 또는 방법이 고른 구간 막대

    lanes는 {줄 이름: [(시작, 끝), ...]}. '정답'으로 시작하는 줄은 진하게
    """
    fig, ax = plt.subplots(figsize=(10, 0.45 * len(lanes) + 1.2))
    light_shade(ax, lights)
    for row, (name, spans) in enumerate(lanes.items()):
        kind = "정답" if name.startswith("정답") else "방법"
        y = len(lanes) - 1 - row
        ax.broken_barh([(a, b - a) for a, b in spans], (y - 0.35, 0.7),
                       color=SPAN_COLORS[kind])
    ax.set_yticks(range(len(lanes)), list(lanes)[::-1])
    ax.set_xlim(0, seconds)
    ax.set_xlabel("영상 시각(초)")
    if lights:  # 범례는 그림 밖 오른쪽(막대를 가리지 않게)
        ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1, 1))
    ax.set_title(title, fontsize=11)
    fig.tight_layout()
    plt.show()


def motion_plot(series, cut, spans, lights, title):
    """움직임 양 곡선과 임곗값 선, 정답 구간(보라)·조명 변화(빗금)"""
    fig, ax = plt.subplots(figsize=(10, 3.2))
    light_shade(ax, lights)
    for n, (a, b) in enumerate(spans):
        ax.axvspan(a, b, color=SPAN_COLORS["방법"], alpha=0.35, lw=0,
                   label="정답 구간" if n == 0 else None)
    ax.plot(series["t"], series["score"], color="black", lw=0.8,
            label="움직임 양")
    ax.axhline(cut, color="#c0392b", ls="--", lw=1,
               label=f"임곗값 {cut:.2f}")
    ax.set_xlim(series["t"].min(), series["t"].max())
    ax.set_xlabel("영상 시각(초)")
    ax.set_ylabel("앞 프레임과 밝기 차이")
    ax.legend(fontsize=8, loc="upper right", ncol=2)
    ax.set_title(title, fontsize=11)
    fig.tight_layout()
    plt.show()
