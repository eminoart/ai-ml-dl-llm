"""8장 표본 표·그림 재료 만들기(저자용, 독자는 실행하지 않는다)

  python make_saved.py      # 현재 폴더의 data/speech_commands_v0.02
saved/ch08-samples.csv.gz(녹음 id·갈래·화자·세트, 소리 없음)와
saved/ch08-pictures.json(첫 그림의 재료: 10ms마다 파형 최저·최고,
멜 스펙트로그램 dB)을 쓴다. 셀 c05가 같은 함수로 다시 뽑아 견준다
"""
from review_kit import audio, config


def main():
    folder = audio.fetch_speech()
    samples = audio.make_samples(audio.speech_table(folder), folder)
    audio.save_samples(samples)
    print("표본:", samples.groupby(["split", "label"]).size().to_dict())
    pictures = [audio.picture_data(audio.load_clip(folder, clip_id),
                                   clip_id, audio.label_of(
                                       clip_id.split("/")[0]))
                for clip_id in config.PICTURE_CLIPS]
    audio.save_pictures(pictures)
    print("저장:", audio.samples_path().name, audio.pictures_path().name)


if __name__ == "__main__":
    main()
