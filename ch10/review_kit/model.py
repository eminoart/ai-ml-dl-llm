"""2·3장 모델: 전처리 파이프라인과 트리·숲·부스팅"""
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (HistGradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from .config import SEED
from .data import CODE_COLUMNS

# 글자 열과 범주 코드 열. 크기 비교에 뜻이 없어 원-핫으로 바꾼다
CATEGORY_COLUMNS = ["Month", "VisitorType", *CODE_COLUMNS]


def preprocess(columns, scale=True):
    """숫자 열은 크기를 맞추고(scale) 범주 열은 원-핫으로 바꾼다

    columns에 적은 열만 쓰고, 표에 있는 나머지 열은 버린다.
    결과는 늘 빽빽한 배열이다(부스팅·신경망은 희소 행렬을 못 받음).
    바뀐 열 이름은 원래 열 이름 그대로(Month_Nov처럼) 붙는다
    """
    cats = [name for name in columns if name in CATEGORY_COLUMNS]
    nums = [name for name in columns if name not in CATEGORY_COLUMNS]
    scaler = StandardScaler() if scale else "passthrough"
    # 학습 때 없던 범주 값이 나오면 오류 대신 모두 0으로 둔다
    encoder = OneHotEncoder(handle_unknown="ignore")
    return ColumnTransformer([("num", scaler, nums),
                              ("cat", encoder, cats)],
                             sparse_threshold=0,
                             verbose_feature_names_out=False)


def make_logistic(columns):
    """전처리 + 로지스틱 회귀. fit하면 전처리도 같은 데이터로 배운다"""
    model = LogisticRegression(max_iter=1000)
    return make_pipeline(preprocess(columns), model)


def make_tree(columns, depth=None):
    """전처리 + 결정 트리. depth=None이면 끝까지 자란다

    트리는 크기를 맞출 필요가 없어 숫자 열은 그대로 넘긴다
    """
    tree = DecisionTreeClassifier(max_depth=depth, random_state=SEED)
    return make_pipeline(preprocess(columns, scale=False), tree)


def make_forest(columns, depth=None):
    """전처리 + 랜덤 포레스트(트리 100그루의 평균)"""
    forest = RandomForestClassifier(max_depth=depth, random_state=SEED)
    return make_pipeline(preprocess(columns, scale=False), forest)


def make_boosting(columns, rate=0.1, leaves=31):
    """전처리 + HistGradientBoosting(앞 트리가 틀린 만큼 다음 트리가 고침)

    rate는 한 번에 고치는 정도(learning_rate), leaves는 트리 하나의
    잎 수(max_leaf_nodes). 학습 세트가 1만 행보다 적어 조기 종료는
    꺼진 채(기본값 'auto') 트리 100개를 끝까지 만든다
    """
    boost = HistGradientBoostingClassifier(
        learning_rate=rate, max_leaf_nodes=leaves, random_state=SEED)
    return make_pipeline(preprocess(columns, scale=False), boost)
