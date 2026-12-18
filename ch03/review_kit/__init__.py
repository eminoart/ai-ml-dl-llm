"""이 책의 검수 모듈. 장마다 기능이 늘어난다"""
from .classify import (COLUMN_MEANINGS, llm_predict, make_prompt,
                       pick_examples, row_to_text, stratified_sample,
                       token_cost)
from .colab import in_colab, result_dir
from .compare import (bootstrap_diff, compare_plot, compare_table,
                      load_compare, record_verdict, save_compare,
                      seconds_text, show_checks, verdict_checks)
from .config import (COUPON_COST, GEMINI_MODEL, KIT_VERSION,
                     MISSED_LOSS, SEED)
from .data import (CODE_COLUMNS, COLUMN_NOTES, add_checkout_duration,
                   load_shoppers)
from .env import check_env
from .explain import (impurity_importance, near_zero_share, shap_one,
                      top_column_counts)
from .llm import ask
from .mlp import (MlpModel, history_table, make_net, measure,
                  to_tensor, train_mlp)
from .model import (CATEGORY_COLUMNS, make_boosting, make_forest,
                    make_logistic, make_tree, preprocess)
from .plot import (corr_heatmap, depth_plot, importance_plot,
                   iris_counts, korean_test_chart, loss_plot,
                   threshold_plot, use_korean_font)
from .report import data_report, leak_suspects
from .score import (costs_at, load_scores, per_1000, pick_depth,
                    pick_model, pick_threshold, row_costs, save_scores,
                    score_table, total_cost)
from .split import load_split, rate_spread, split_save

__version__ = KIT_VERSION
