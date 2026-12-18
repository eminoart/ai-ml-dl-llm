from review_kit import (drop_duplicates, load_reviews, review_plot,
                        split_reviews, text_checks, use_korean_font)

# 커밋을 박은 주소에서 리뷰 20만 건을 받는다(sha256 확인)
reviews = load_reviews()
print(f"불만(1~2점) 비율 {reviews['label'].mean():.2%}: 배포처가 "
      "반반으로 맞춰 뽑은 값(실제 쇼핑몰 비율과 다름)")
# 텍스트 점검표: 글자 수, 짧은 글, 빈 글, 중복, 엇갈린 별점
text_checks(reviews)
use_korean_font()  # 그림의 한글이 보이게
review_plot(reviews)
# 같은 글은 하나만 남기고 1장처럼 60/20/20으로 나눈다
clean = drop_duplicates(reviews)
train, valid, test = split_reviews(clean)
y_train, y_valid, y_test = (part["label"].to_numpy()
                            for part in (train, valid, test))
