from review_kit import SEED, in_colab, result_dir, split_save

# 같은 seed로 다시 나눠 드라이브 ml-review/ch01에 CSV로 저장한다
folder = result_dir("ch01")
parts = split_save(clean, "Revenue", seed=SEED, folder=folder)

if in_colab():  # 세션을 끊기 전에 드라이브에 다 쓰고 연결을 푼다
    from google.colab import drive
    drive.flush_and_unmount()
