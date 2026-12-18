"""7장 미세 조정 저장 결과 만들기(개발자용, 독자는 실행하지 않는다)

  python make_ft_saved.py small    # KoELECTRA-small seed 42·43·44
  python make_ft_saved.py base     # KcELECTRA-base seed 42(참고 줄)
  python make_ft_saved.py contam   # 테스트 2,000건을 섞은 small seed 42
리뷰 파일 폴더는 환경 변수 REVIEW_DIR(없으면 ./data, 없으면 받는다).
셀(c02·c07·c13)과 같은 함수·같은 표본으로 배우고 saved/ch07-ft/에
확률·손실·설정만 저장한다(가중치는 넣지 않음). 이미 저장된 이름은
건너뛰므로 중간에 끊겨도 같은 명령으로 이어 간다
"""
import os
import sys
from pathlib import Path

from review_kit import config
from review_kit.plm import fine_tune_run, run_folder, save_run
from review_kit.sample import mix_test, sample_reviews
from review_kit.text import drop_duplicates, load_reviews, split_reviews


def sets():
    """셀 c02와 같은 나누기, c07과 같은 학습·검증 표본"""
    folder = Path(os.environ.get("REVIEW_DIR", "data"))
    clean = drop_duplicates(load_reviews(folder))
    train, valid, test = split_reviews(clean)
    ft_train = sample_reviews(train, config.FT_ROWS)
    ft_valid = sample_reviews(valid, config.FT_VALID_ROWS)
    return ft_train, ft_valid, test


def plans(stage, ft_train, test):
    """(저장 이름, 모델, 학습 표, seed, 학습률) 목록"""
    if stage == "small":
        return [(f"small-{seed}", config.SMALL_MODEL, ft_train, seed,
                 config.FT_RATE) for seed in config.FT_SEEDS]
    if stage == "base":
        return [("base-42", config.BASE_MODEL, ft_train, 42,
                 config.BASE_RATE)]
    if stage == "contam":
        mixed, _ = mix_test(ft_train, test)
        return [("contam-42", config.SMALL_MODEL, mixed, 42,
                 config.FT_RATE)]
    raise SystemExit(f"모르는 단계: {stage}")


def main(stage):
    ft_train, ft_valid, test = sets()
    for name, spec, train, seed, rate in plans(stage, ft_train, test):
        if (run_folder() / f"{name}.json").exists():
            print(f"{name}: 이미 저장됨, 건너뜀")
            continue
        print(f"{name}: {spec[0]} 학습 {len(train):,}건 시작", flush=True)
        run = fine_tune_run(spec, train, ft_valid, test, seed, rate)
        save_run(run, name)
        print(f"{name}: 학습 {run.seconds:.0f}초 · 테스트 예측 "
              f"{run.predict_seconds:.0f}초 · 가장 좋은 에폭 "
              f"{run.best_epoch}", flush=True)
        print(run.history.round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
