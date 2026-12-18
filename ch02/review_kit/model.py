"""2장 모델: 전처리 파이프라인과 로지스틱 회귀·결정 트리"""
from sklearn.compose import ColumnTransformer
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

    columns에 적은 열만 쓰고, 표에 있는 나머지 열은 버린다
    """
    cats = [name for name in columns if name in CATEGORY_COLUMNS]
    nums = [name for name in columns if name not in CATEGORY_COLUMNS]
    scaler = StandardScaler() if scale else "passthrough"
    # 학습 때 없던 범주 값이 나오면 오류 대신 모두 0으로 둔다
    encoder = OneHotEncoder(handle_unknown="ignore")
    return ColumnTransformer([("num", scaler, nums),
                              ("cat", encoder, cats)])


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
