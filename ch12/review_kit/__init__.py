"""이 책의 검수 모듈. 장마다 기능이 늘어난다"""
from . import audio  # 8장 소리(9장도 쓴다)
from . import speech  # 9장 받아쓰기·합성 음성
from . import video  # 10장 영상
from . import retrieval  # 11장 사내 문서 검색
from . import summary  # 12장 판정 모으기·보고서
from .classify import (COLUMN_MEANINGS, llm_predict, make_prompt,
                       pick_examples, row_to_text, stratified_sample,
                       token_cost)
from .cnn import (CnnModel, class_weights, cnn_or_saved, embed,
                  load_cnn, load_resnet, make_cnn, pick_device,
                  save_cnn, to_images, train_cnn)
from .colab import in_colab, mount_drive, result_dir
from .compare import (boot_text, bootstrap_diff, bootstrap_recall,
                      close_limit, compare_plot, compare_table,
                      is_close, is_win,
                      load_compare, one_sample_step, recall_table,
                      record_verdict, rows_from_record, save_compare,
                      save_preds,
                      seconds_text, show_checks, stage_plot,
                      stage_table, verdict_checks)
from .compare import front_plot, front_table
from .config import (COUPON_COST, GEMINI_MODEL, KIT_VERSION, LEXICON,
                     MISSED_COMPLAINT, MISSED_LOSS, REVIEW_COST, SEED)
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
from .plot import (bar_plot, confusion_plot, contam_plot, contrib_plot,
                   corr_heatmap, depth_plot, importance_plot, iris_counts,
                   korean_test_chart, loss_plot, recall_plot,
                   review_plot, shots_plot, steps_plot, sure_plot,
                   threshold_plot, use_korean_font)
from .plot import reject_plot, sound_plot
from .plot import cer_plot, diff_plot, tts_mel_plot
from .plot import frame_strip, motion_plot, timeline_plot
from .report import data_report, leak_suspects
from .score import (class_recall, costs_at, defect_recall, false_alarm,
                    fit_row, load_scores, per_1000, pick_by_recall,
                    pick_depth, pick_model, pick_threshold, row_costs,
                    save_scores, score_table, total_cost, wafer_scores)
from .sentiment import (cost_1000, cut_table, fit_text_model,
                        flag_scores, fold_costs, make_model, pick_cut,
                        review_cost, suspect_reviews, total_contrib,
                        word_contrib, word_weights)
from .split import load_split, rate_spread, split_save
from .text import (analyze, drop_duplicates, keep_tags, lexicon_hits,
                   lexicon_score, load_morphs, load_reviews, mask,
                   side_conflicts, split_reviews, substring_only,
                   text_checks, top_words)
from .vision import (PATTERN_NOTES, answer_table, answer_title,
                     catch_up, changed_share, class_rows, conflict_pair,
                     confused_pairs, disagreements, guide_text,
                     holdout_scores, holdout_train, label_conflicts,
                     most_common, new_defect_check, parse_wafer,
                     pattern_name, recall_of, suspect_labels,
                     wafer_parts, wafer_png, wafer_predict)
from .wafer import (CLASSES, FEATURES, cache_folder, count_table,
                    draw_wafer, group_split, load_wafers, lot_fold_scores,
                    random_split, shared_lots, shared_maps, split_table,
                    thin_normal, wafer_features, wafer_gallery, wafer_grid)

__version__ = KIT_VERSION
