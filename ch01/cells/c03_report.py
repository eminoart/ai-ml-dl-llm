from review_kit import COLUMN_NOTES, data_report

# 열마다 형식(dtype)·결측 수(isna)·고유값 수(nunique)를 한 표로 본다
report = data_report(df, "Revenue", notes=COLUMN_NOTES)
