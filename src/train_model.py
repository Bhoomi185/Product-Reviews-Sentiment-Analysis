import pandas as pd
import re
import nltk
import joblib

from nltk.corpus import stopwords

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from imblearn.over_sampling import SMOTE

# Download stopwords
nltk.download("stopwords")

# ============================
# Load Dataset
# ============================
df = pd.read_csv("Dataset/Datafiniti_Amazon_Consumer_Reviews_of_Amazon_Products.csv")

# Keep required columns
df = df[["reviews.text", "reviews.rating"]]

# Remove missing values
df.dropna(inplace=True)

# ============================
# Create Sentiment Labels
# ============================
def get_sentiment(rating):
    if rating >= 4:
        return "Positive"
    elif rating == 3:
        return "Neutral"
    else:
        return "Negative"

df["Sentiment"] = df["reviews.rating"].apply(get_sentiment)

# ============================
# Clean Text
# ============================
stop_words = set(stopwords.words("english"))

def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    words = text.split()
    words = [word for word in words if word not in stop_words]
    return " ".join(words)

df["Cleaned_Review"] = df["reviews.text"].apply(clean_text)

# ============================
# Features and Labels
# ============================
X = df["Cleaned_Review"]
y = df["Sentiment"]

# ============================
# Train Test Split
# ============================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ============================
# TF-IDF
# ============================
vectorizer = TfidfVectorizer(
    max_features=7000,
    ngram_range=(1,2),
    stop_words="english"
)

X_train = vectorizer.fit_transform(X_train)
X_test = vectorizer.transform(X_test)

# ============================
# Balance Training Data
# ============================
smote = SMOTE(random_state=42)

X_train_balanced, y_train_balanced = smote.fit_resample(
    X_train.toarray(),
    y_train
)

# ============================
# Train Model
# ============================
model = LogisticRegression(
    class_weight="balanced",
    max_iter=1000,
    random_state=42
)

model.fit(X_train_balanced, y_train_balanced)

# ============================
# Prediction
# ============================
y_pred = model.predict(X_test.toarray())

# ============================
# Results
# ============================
print("\nAccuracy:\n")
print(accuracy_score(y_test, y_pred))

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:\n")
print(confusion_matrix(y_test, y_pred))

# ============================
# Save Model
# ============================
joblib.dump(model, "models/sentiment_model.pkl")
joblib.dump(vectorizer, "models/vectorizer.pkl")

print("\nModel and Vectorizer saved successfully!")