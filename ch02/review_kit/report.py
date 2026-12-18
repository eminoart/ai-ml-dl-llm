"""표 점검: 데이터 점검표와 누수 의심 표"""
import pandas as pd
from pandas.api import types
from sklearn.metrics import roc_auc_score

# 열 하나로 정답을 이만큼 잘 가르면 확인 대상으로 표시한다
SUSPECT_SCORE = 0.8
# 값이 있는 비율이 정답 쪽과 아닌 쪽에서 이만큼 차이 나도 표시한다
SUSPECT_GAP = 0.5
FLAG = "확인 필요"
NOTICE = ("표시는 누수라는 뜻이 아니고, 표시가 없다고 안전하다는 뜻도 "
          "아닙니다. 예측 시점에 이 값이 있는지로 판단합니다.")
WIDE = "display.unicode.east_asian_width"


def show(table, formatters=None, float_format=None):
    """한글 폭을 맞춰 표를 출력한다"""
    with pd.option_context(WIDE, True, "display.width", 200):
        print(table.to_string(index=False, formatters=formatters,
                              float_format=float_format))


def is_number(column):
    """참거짓이 아닌 숫자 열이면 True"""
    return (types.is_numeric_dtype(column)
            and not types.is_bool_dtype(column))


def separation(column, y):
    """열 하나로 정답을 얼마나 잘 가르나(0.5 못 가름 ~ 1.0 완벽)

    값 크기 순서가 정답 순서와 얼마나 맞는지(ROC AUC)를 잰다.
    글자·참거짓 열은 값마다 정답 비율로 바꿔 잰다
    """
    if not is_number(column):
        column = y.groupby(column).transform("mean")
    column = column.fillna(column.median())
    score = roc_auc_score(y, column)
    return max(score, 1 - score)  # 값이 작을수록 정답인 열도 같이 친다


def has_value(column):
    """값이 있는(0도 빈칸도 아닌) 비율"""
    return (column.notna() & (column != 0)).mean()


def suspect_row(name, column, y):
    """누수 의심 표의 한 줄"""
    score = separation(column, y)
    row = {"열 이름": name, "가르는 정도": round(score, 3),
           "값 있음(정답)": "-", "값 있음(정답 아님)": "-"}
    gap = 0.0
    if is_number(column):
        yes, no = has_value(column[y]), has_value(column[~y])
        row["값 있음(정답)"] = f"{yes:.1%}"
        row["값 있음(정답 아님)"] = f"{no:.1%}"
        gap = abs(yes - no)  # 어느 쪽이 많든 차이만 본다
    flagged = score >= SUSPECT_SCORE or gap >= SUSPECT_GAP
    row["표시"] = FLAG if flagged else ""
    return row


def suspect_table(df, target, positive=True):
    """모든 열의 누수 의심 표(가르는 정도가 큰 순서)"""
    y = df[target] == positive
    rows = [suspect_row(name, df[name], y)
            for name in df.columns if name != target]
    table = pd.DataFrame(rows)
    return table.sort_values("가르는 정도", ascending=False,
                             ignore_index=True)


def leak_suspects(df, target, positive=True, top=6):
    """열 하나로 정답을 너무 잘 가르는 열을 찾아 표로 보여 준다"""
    table = suspect_table(df, target, positive)
    show(table.head(top))
    print(f"기준(가르는 정도 {SUSPECT_SCORE} 이상 또는 값이 있는 "
          f"비율 차이 {SUSPECT_GAP:.0%}p 이상)을 넘음 → {FLAG}")
    print(NOTICE)
    return table


def example_values(column, count=3):
    """앞쪽에 나오는 서로 다른 값 몇 개"""
    values = column.dropna().unique()[:count]
    return ", ".join(f"{v:g}" if isinstance(v, float) else str(v)
                     for v in values)


def memo_for(name, target, flagged, notes):
    """메모 칸: 정답 열·누수 의심 표시 + 열의 짧은 뜻"""
    parts = []
    if name == target:
        parts.append("정답 열")
    if name in flagged:
        parts.append("누수 의심")
    if name in notes:
        parts.append(notes[name])
    return ", ".join(parts)


def data_report(df, target, notes=None, positive=True):
    """열마다 형식·결측·고유값·예시 값·메모를 보이고 중복 행을 센다"""
    notes = notes or {}
    suspects = suspect_table(df, target, positive)
    flagged = set(suspects.loc[suspects["표시"] == FLAG, "열 이름"])
    rows = [{
        "열 이름": name,
        "형식": str(df[name].dtype),
        "결측 수": int(df[name].isna().sum()),
        "고유값 수": int(df[name].nunique()),
        "예시 값": example_values(df[name]),
        "메모": memo_for(name, target, flagged, notes),
    } for name in df.columns]
    table = pd.DataFrame(rows)
    show(table)
    print(f"{len(df):,}행, 중복 행 {df.duplicated().sum():,}개")
    return table
