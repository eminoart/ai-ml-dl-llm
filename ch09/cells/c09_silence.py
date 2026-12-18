# c09_silence
import numpy as np

# 틀린 장면: 말이 없는 5초(아주 작은 잡음)를 받아쓰게 하면?
quiet = np.random.default_rng(0).normal(0, 0.001, 5 * 16_000)
quiet = quiet.astype("float32")
for name, asr in asrs.items():
    said = asr({"raw": quiet, "sampling_rate": 16_000},
               generate_kwargs=config.WHISPER_OPTIONS)["text"].strip()
    print(f"{name}: {said[:30]!r}{'…' if len(said) > 30 else ''} "
          f"(글자 {len(said)}개)")
