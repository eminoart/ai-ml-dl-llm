from review_kit import use_korean_font

use_korean_font()
counts.plot.bar(title="붓꽃 품종별 개수", rot=0)
plt.ylabel("개수")
plt.show()
