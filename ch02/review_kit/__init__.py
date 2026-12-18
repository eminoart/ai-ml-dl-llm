"""이 책의 검수 모듈. 장마다 기능이 늘어난다"""
from .colab import in_colab, result_dir
from .config import (COUPON_COST, GEMINI_MODEL, KIT_VERSION,
                     MISSED_LOSS, SEED)
from .data import (CODE_COLUMNS, COLUMN_NOTES, add_checkout_duration,
                   load_shoppers)
from .env import check_env
from .llm import ask
from .model import CATEGORY_COLUMNS, make_logistic, make_tree
from .plot import (corr_heatmap, depth_plot, iris_counts,
                   korean_test_chart, threshold_plot, use_korean_font)
from .report import data_report, leak_suspects
from .score import (load_scores, pick_depth, pick_threshold,
                    save_scores, score_table, total_cost)
from .split import load_split, rate_spread, split_save

__version__ = KIT_VERSION
