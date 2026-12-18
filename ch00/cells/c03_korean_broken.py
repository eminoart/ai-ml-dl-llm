import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import load_iris

# 붓꽃 150송이의 품종을 센다
iris = load_iris()
species = pd.Series(iris.target_names[iris.target], name="품종")
counts = species.value_counts().sort_index()

plt.rcdefaults()  # 한글 설정 전 기본값으로 되돌린다
counts.plot.bar(title="붓꽃 품종별 개수", rot=0)
plt.ylabel("개수")
plt.show()
