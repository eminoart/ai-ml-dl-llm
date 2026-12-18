"""실습 환경 점검: 버전 표와 장치"""
import datetime
import platform
import sys
from importlib import metadata

import pandas as pd

from .config import BOOK_VERSIONS, GEMINI_MODEL, MINOR_STRICT

# 설치 이름과 import 이름이 다른 것
IMPORT_NAMES = {
    "scikit-learn": "sklearn",
    "google-genai": "google.genai",
    "koreanize-matplotlib": "koreanize_matplotlib",
    "pillow": "PIL",
    "kiwipiepy_model": "kiwipiepy_model",
}


def installed_version(name):
    """설치된 버전. 없으면 None"""
    if name == "python":
        return platform.python_version()
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def loaded_version(name):
    """이미 불러온 모듈의 버전. 안 불러왔거나 모르면 None"""
    module = sys.modules.get(IMPORT_NAMES.get(name, name))
    return getattr(module, "__version__", None)


def compare_version(installed, book, strict=False):
    """설치 버전과 책 버전을 비교한 한 마디

    strict면 부 버전(가운데 숫자)이 달라도 경고한다
    """
    if installed is None:
        return "설치 안 됨"
    have = installed.split("+")[0].split(".")  # 2.14.1+cu130 → 2.14.1
    want = book.split(".")
    if have == want:
        return "같음"
    if have[0] != want[0]:
        return "경고: 주 버전 다름"
    if not strict:
        return "주 버전 같음"
    if have[1:2] != want[1:2]:
        return "경고: 부 버전 다름"
    return "부 버전 같음"


def match_label(name, book):
    """버전 표의 일치 칸"""
    installed = installed_version(name)
    loaded = loaded_version(name)
    if installed and loaded and loaded != installed:
        return "경고: 재시작 필요"  # 메모리에는 옛 버전이 있다
    return compare_version(installed, book, name in MINOR_STRICT)


def version_table():
    """이름·설치 버전·책 버전·일치 표"""
    rows = []
    for name, book in BOOK_VERSIONS.items():
        installed = installed_version(name)
        rows.append({
            "이름": name,
            "설치 버전": installed or "-",
            "책 버전": book,
            "일치": match_label(name, book),
        })
    return pd.DataFrame(rows)


def device_name():
    """GPU 이름 또는 CPU"""
    try:
        import torch
    except ImportError:
        return "CPU (torch 없음)"
    if torch.cuda.is_available():
        return "GPU " + torch.cuda.get_device_name(0)
    return "CPU"


def check_env():
    """실행일·모델, 버전 표, 장치를 출력하고 버전 표를 돌려준다"""
    today = datetime.date.today().isoformat()
    print(f"실행일 {today} / Gemini 모델 {GEMINI_MODEL}")
    table = version_table()
    wide = "display.unicode.east_asian_width"
    with pd.option_context(wide, True):
        print(table.to_string(index=False))
    warnings = table["일치"].str.startswith("경고").sum()
    if warnings or (table["일치"] == "설치 안 됨").any():
        print("경고이거나 설치 안 된 패키지는 결과가 책과 다를 수 있음")
    if (table["일치"] == "경고: 재시작 필요").any():
        print("재시작 필요: 세션을 다시 시작하고 준비 셀부터 실행")
    print("장치:", device_name())
    return table
