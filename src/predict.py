import re
import joblib
from nltk.corpus import stopwords

# Load saved model and vectorizer
model = joblib.load("models/sentiment_model.pkl")
vectorizer = joblib.load("models/vectorizer.pkl")

stop_words = set(stopwords.words("english"))

# Text preprocessing
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    words = text.split()
    words = [word for word in words if word not in stop_words]
    return " ".join(words)

# Take user input
review = input("Enter your product review:\n")

# Clean review
review = clean_text(review)

# Convert to TF-IDF
review_vector = vectorizer.transform([review])

# Predict
prediction = model.predict(review_vector)

print("\nPredicted Sentiment:", prediction[0])