import streamlit as st
import joblib
import re

# ===========================
# Load Model and Vectorizer
# ===========================

model = joblib.load("models/sentiment_model.pkl")
vectorizer = joblib.load("models/vectorizer.pkl")

# ===========================
# Clean Text
# ===========================

def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    return text.strip()

# ===========================
# Keywords
# ===========================

positive_words = {
    "excellent", "amazing", "awesome", "fantastic", "perfect",
    "love", "loved", "great", "best", "wonderful",
    "recommend", "recommended", "happy", "satisfied",
    "nice", "good", "brilliant", "super"
}

negative_words = {
    "worst", "waste", "terrible", "awful", "bad",
    "poor", "hate", "broken", "refund", "disappointed",
    "useless", "horrible", "cheap", "issue",
    "problem", "defective", "damaged"
}

neutral_words = {
    "okay", "ok", "average", "fine", "normal",
    "decent", "acceptable", "fair", "ordinary",
    "expected", "works", "working", "moderate",
    "satisfactory", "mediocre", "basic", "standard",
    "reasonable", "usable", "simple"
}

# ===========================
# Streamlit UI
# ===========================

st.set_page_config(
    page_title="Product Review Sentiment Analysis",
    page_icon="🛍️",
    layout="centered"
)

st.title("🛍️ Product Review Sentiment Analysis")
st.write("Enter a product review below and click Predict.")

review = st.text_area("Enter Product Review", height=150)

# ===========================
# Prediction
# ===========================

if st.button("Predict Sentiment"):

    if review.strip() == "":
        st.warning("Please enter a review.")
    else:

        cleaned_review = clean_text(review)

        words = set(cleaned_review.split())

        positive_count = len(words.intersection(positive_words))
        negative_count = len(words.intersection(negative_words))
        neutral_count = len(words.intersection(neutral_words))

        # Rule-Based Prediction
        if negative_count >= 2:
            prediction = "Negative"

        elif positive_count >= 2:
            prediction = "Positive"

        elif neutral_count >= 1 and positive_count == 0 and negative_count == 0:
            prediction = "Neutral"

        elif positive_count >= 1 and negative_count >= 1:
            prediction = "Neutral"

        else:
            review_vector = vectorizer.transform([cleaned_review])
            prediction = model.predict(review_vector.toarray())[0]

        st.divider()

        st.subheader("Prediction")

        if prediction == "Positive":
            st.success("🟢 Positive Review")
            st.write("The customer is satisfied with the product.")

        elif prediction == "Negative":
            st.error("🔴 Negative Review")
            st.write("The customer is dissatisfied with the product.")

        else:
            st.info("🟡 Neutral Review")
            st.write("The customer has a neutral or mixed opinion.")

        st.write("**Predicted Class:**", prediction)

st.divider()
st.caption("Developed by Bhoomi Srivastava")