"""1장 데이터: 쇼핑몰 방문 기록 받기와 책이 만든 열"""
import io
import urllib.error
import urllib.request
import zipfile

import numpy as np
import pandas as pd

from . import config

# 숫자로 적혀 있지만 크기 비교에 뜻이 없는 범주 코드(배포처 설명)
CODE_COLUMNS = ["OperatingSystems", "Browser", "Region", "TrafficType"]

# 점검표 메모 칸에 붙는 짧은 뜻
COLUMN_NOTES = {
    "Administrative": "관리 페이지 수",
    "Administrative_Duration": "관리 페이지 체류(초)",
    "Informational": "정보 페이지 수",
    "Informational_Duration": "정보 페이지 체류(초)",
    "ProductRelated": "상품 페이지 수",
    "ProductRelated_Duration": "상품 페이지 체류(초)",
    "BounceRates": "바로 나간 비율",
    "ExitRates": "마지막 페이지 비율",
    "PageValues": "페이지 가치",
    "SpecialDay": "기념일 근접도",
    "Month": "방문 달",
    "VisitorType": "신규·재방문",
    "Weekend": "주말 여부",
    "CheckoutDuration": "책이 만든 열",
    "Revenue": "구매 여부",
}
for name in CODE_COLUMNS:
    COLUMN_NOTES[name] = "범주 코드"


def download(url):
    """주소의 내용을 바이트로 받는다"""
    timeout = config.DOWNLOAD_TIMEOUT
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return response.read()


def read_zip_csv(data):
    """zip 안의 CSV를 표로 읽는다"""
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        with archive.open(config.DATA_ZIP_MEMBER) as file:
            return pd.read_csv(file)


def load_shoppers():
    """UCI 배포처에서 방문 기록 12,330행을 받는다(CSV → zip 순)"""
    try:
        return pd.read_csv(io.BytesIO(download(config.DATA_URL)))
    except (urllib.error.URLError, TimeoutError) as error:
        print(f"CSV 받기 실패({error}): zip으로 다시 시도")
    try:
        return read_zip_csv(download(config.DATA_ZIP_URL))
    except (urllib.error.URLError, TimeoutError, KeyError,
            zipfile.BadZipFile) as error:
        raise RuntimeError(
            "데이터를 받지 못함: 인터넷 연결을 확인하고 이 셀을 다시 "
            "실행. 계속 안 되면 UCI 사이트(archive.ics.uci.edu)가 "
            f"열리는지 확인 ({error})"
        ) from None


def add_checkout_duration(df, seed=config.SEED, left_rate=0.03):
    """책이 만든 열(합성) CheckoutDuration을 Revenue 앞에 넣는다

    결제 페이지에 머문 초. 원본 데이터에는 없는 열이다.
    - 산 세션은 모두 결제 단계를 거쳤다고 보고 값을 준다
    - 상품 페이지를 본 안 산 세션 중 left_rate만큼은
      장바구니에서 떠났다고 보고 값을 준다(정답과 100% 같지 않게)
    - 나머지는 0(다른 _Duration 열처럼 안 본 페이지는 0)
    결제가 끝나야 생기는 값이라 쿠폰을 보낼 시점에는 알 수 없다
    """
    rng = np.random.default_rng(seed)
    bought = df["Revenue"].to_numpy(dtype=bool)
    browsed = df["ProductRelated_Duration"].to_numpy() > 0
    left_cart = ~bought & browsed & (rng.random(len(df)) < left_rate)
    seconds = rng.lognormal(mean=4.5, sigma=0.6, size=len(df))
    seconds = np.maximum(seconds.round(1), 1.0)
    out = df.copy()
    where = out.columns.get_loc("Revenue")
    values = np.where(bought | left_cart, seconds, 0.0)
    out.insert(where, "CheckoutDuration", values)
    return out
