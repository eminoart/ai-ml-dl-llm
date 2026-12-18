"""이 책의 검수 모듈. 장마다 기능이 늘어난다"""
from .colab import in_colab, result_dir
from .config import GEMINI_MODEL, KIT_VERSION, SEED
from .data import (CODE_COLUMNS, COLUMN_NOTES, add_checkout_duration,
                   load_shoppers)
from .env import check_env
from .llm import ask
from .plot import (corr_heatmap, iris_counts, korean_test_chart,
                   use_korean_font)
from .report import data_report, leak_suspects
from .split import rate_spread, split_save

__version__ = KIT_VERSION
