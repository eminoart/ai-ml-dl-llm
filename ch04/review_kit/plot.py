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
