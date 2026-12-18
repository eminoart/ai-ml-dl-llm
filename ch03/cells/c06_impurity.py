import pandas as pd
from review_kit import (importance_plot, impurity_importance,
                        use_korean_font)

use_korean_font()  # 그림의 한글이 보이게
# 숲이 학습 중에 스스로 매긴 중요도(원-핫 열은 원래 열로 합침)
impurity = impurity_importance(best, X_train.columns)
ranks = pd.DataFrame({
    "순열 중요도 순위": perm.rank(ascending=False).astype(int),
    "불순도 중요도 순위": impurity.rank(ascending=False).astype(int),
    "고유값 수": X_train.nunique(),
})
print(ranks.sort_values("순열 중요도 순위"))
importance_plot(perm, impurity, "순열 중요도(검증 세트 PR-AUC 하락)",
                "불순도 중요도(학습 중 숲이 매김)", error=perm_std)
