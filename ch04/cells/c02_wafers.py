from review_kit import count_table, load_wafers

# 원 배포처 zip(약 345MB)을 받아 지문(sha256)을 맞춰 보고,
# Python/ 폴더만 풀어 라벨 있는 맵을 32×32로 줄인다.
# 줄인 맵은 캐시(.npz)로 남겨 두 번째부터는 그것만 읽는다
maps, info = load_wafers()
y = info["label"].to_numpy()  # 0 정상(none), 1~8 결함 패턴
lots = info["lotName"].to_numpy()  # 로트: 같이 만든 웨이퍼 묶음
print("맵 배열:", maps.shape, "/ 로트 수:", f"{len(set(lots)):,}")
print(count_table(info).to_string(index=False))
