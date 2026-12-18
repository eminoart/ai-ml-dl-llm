from review_kit import ask

answer = ask("머신러닝을 한 문장으로 설명해 주세요.",
             cache_key="ch00-hello")
print(answer)
