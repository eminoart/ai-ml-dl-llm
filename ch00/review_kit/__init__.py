"""이 책의 검수 모듈. 장마다 기능이 늘어난다"""
from .colab import in_colab, result_dir
from .config import GEMINI_MODEL, KIT_VERSION
from .env import check_env
from .llm import ask
from .plot import iris_counts, korean_test_chart, use_korean_font

__version__ = KIT_VERSION
