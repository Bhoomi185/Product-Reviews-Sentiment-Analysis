import pandas as pd
import re
import nltk
from nltk.corpus import stopwords

# Download stopwords (only required the first time)
nltk.download('stopwords')

# -----------------------------
# Load Dataset
# -----------------------------
df = pd.read_csv("Dataset/Datafiniti_Amazon_Consumer_Reviews_of_Amazon_Products.csv")

# -----------------------------
# Select Required Columns
# -----------------------------
df = df[["reviews.text", "reviews.rating"]]

# -----------------------------
# Remove Missing Values
# -----------------------------
df = df.dropna()

# -----------------------------
# Convert Ratings into Sentiment
# -----------------------------
def get_sentiment(rating):
    if rating >= 4:
        return "Positive"
    elif rating == 3:
        return "Neutral"
    else:
        return "Negative"

df["Sentiment"] = df["reviews.rating"].apply(get_sentiment)

# -----------------------------
# Clean Review Text
# -----------------------------
def clean_text(text):
    # Convert to lowercase
    text = text.lower()

    # Remove punctuation and numbers
    text = re.sub(r'[^a-zA-Z\s]', '', text)

    # Remove extra spaces
    text = re.sub(r'\s+', ' ', text).strip()

    return text

df["Cleaned_Review"] = df["reviews.text"].apply(clean_text)

# -----------------------------
# Remove Stopwords
# -----------------------------
stop_words = set(stopwords.words('english'))

def remove_stopwords(text):
    words = text.split()
    filtered_words = [word for word in words if word not in stop_words]
    return " ".join(filtered_words)

df["Final_Review"] = df["Cleaned_Review"].apply(remove_stopwords)

# -----------------------------
# Display Output
# -----------------------------
print("\nFirst 10 Cleaned Reviews:\n")
print(df[["reviews.text", "Final_Review", "Sentiment"]].head(10))

print("\nSentiment Count:\n")
print(df["Sentiment"].value_counts())

print("\nDataset Shape:")
print(df.shape)