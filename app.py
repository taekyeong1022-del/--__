import pickle
import re
from pathlib import Path

import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences


BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "fake_news_model.keras"
TOKENIZER_PATH = BASE_DIR / "tokenizer.pkl"

max_length = 30


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^a-zA-Z0-9\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


@st.cache_resource
def load_model_and_tokenizer():
    model = tf.keras.models.load_model(MODEL_PATH)

    with open(TOKENIZER_PATH, "rb") as file:
        tokenizer = pickle.load(file)

    return model, tokenizer


def predict_news(title, model, tokenizer):
    cleaned = clean_text(title)

    seq = tokenizer.texts_to_sequences([cleaned])

    pad = pad_sequences(
        seq,
        maxlen=max_length,
        padding="post",
        truncating="post"
    )

    prob = float(model.predict(pad, verbose=0)[0][0])

    real_prob = prob
    fake_prob = 1 - prob

    if real_prob >= 0.5:
        result = "Real News"
        confidence = real_prob
    else:
        result = "Fake News"
        confidence = fake_prob

    return result, fake_prob, real_prob, confidence


st.set_page_config(
    page_title="Fake News Detector",
    page_icon="📰",
    layout="centered"
)


st.title("가짜 뉴스 판별 웹사이트")

st.write(
    "뉴스 제목을 입력하면 인공지능 모델이 "
    "가짜 뉴스인지 진짜 뉴스인지 예측합니다."
)


model, tokenizer = load_model_and_tokenizer()


title = st.text_area(
    "뉴스 제목 입력",
    placeholder="뉴스 제목을 입력하세요.",
    height=120
)


if st.button("판별하기"):
    if title.strip() == "":
        st.warning("뉴스 제목을 입력해 주세요.")
    else:
        result, fake_prob, real_prob, confidence = predict_news(
            title,
            model,
            tokenizer
        )

        if result == "Fake News":
            st.error(f"판별 결과: {result}")
        else:
            st.success(f"판별 결과: {result}")

        st.metric("신뢰도", f"{confidence * 100:.2f}%")

        st.subheader("예측 확률")

        st.write(f"Fake News 확률: {fake_prob * 100:.2f}%")
        st.progress(fake_prob)

        st.write(f"Real News 확률: {real_prob * 100:.2f}%")
        st.progress(real_prob)

        st.caption(
            "이 결과는 뉴스 제목의 표현 패턴을 바탕으로 한 예측이며, "
            "실제 사실 여부를 완전히 검증하는 것은 아닙니다."
        )
