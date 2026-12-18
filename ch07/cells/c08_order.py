# 6장 순서 예문 두 개(책이 만든 문장)의 불만 확률(seed마다)
for seed, run in ft_runs.items():
    print(f"seed {seed}:", " · ".join(
        f"'{text}' {proba:.2f}" for text, proba in run.probes.items()))
