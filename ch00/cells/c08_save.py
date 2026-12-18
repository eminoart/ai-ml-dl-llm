from review_kit import in_colab, result_dir

# 품종별 개수를 드라이브에 저장한다
path = result_dir("ch00") / "iris_counts.csv"
counts.to_csv(path)
print("저장:", path)

if in_colab():  # 세션을 끊기 전에 드라이브에 다 쓰고 연결을 푼다
    from google.colab import drive
    drive.flush_and_unmount()
