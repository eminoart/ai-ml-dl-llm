from review_kit import CLASSES, wafer_features
from review_kit.wafer import FEATURE_NOTES

# 맵마다 사람이 보는 기준 10개를 숫자로(17만여 장, CPU로 십몇 초)
feats = wafer_features(maps)
for name, note in FEATURE_NOTES.items():
    print(f"- {name}: {note}")
X_train, X_valid, X_test = (feats.iloc[rows] for rows in
                            (train_rows, valid_rows, test_rows))
# 패턴마다 특징 평균: 눈으로 보는 차이가 숫자에도 보이나
means = feats.groupby(info["pattern"]).mean().reindex(CLASSES)
print(means.T.round(2).to_string())
