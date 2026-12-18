"""한글 그래프 설정과 확인용 그래프"""
from importlib import metadata

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import font_manager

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
