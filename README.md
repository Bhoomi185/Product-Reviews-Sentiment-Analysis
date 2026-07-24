# 🛍️ Product Review Sentiment Analysis

## 📌 Project Overview

This project performs sentiment analysis on Amazon product reviews using Machine Learning. It classifies customer reviews into three categories:

- 😊 Positive
- 😐 Neutral
- 😞 Negative

The project includes a user-friendly Streamlit web application where users can enter a product review and instantly receive the predicted sentiment.

---

## 🎯 Objectives

- Analyze customer product reviews.
- Classify reviews into Positive, Neutral, and Negative sentiments.
- Build a Machine Learning model using Natural Language Processing (NLP).
- Deploy the model using Streamlit.

---

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- NLTK
- Streamlit
- Joblib

---

## 📂 Dataset

Dataset Used:

Amazon Consumer Reviews Dataset

Main Columns:

- reviews.text
- reviews.rating

Sentiment Labels:

- Rating 4–5 → Positive
- Rating 3 → Neutral
- Rating 1–2 → Negative

---

## 📊 Data Preprocessing

- Removed missing values
- Converted ratings into sentiment labels
- Cleaned review text
- Removed punctuation
- Converted text to lowercase
- Removed stopwords
- Applied TF-IDF Vectorization

---

## 🤖 Machine Learning Model

Model Used:

- Logistic Regression

Feature Extraction:

- TF-IDF Vectorizer

---

## 📈 Model Performance

Accuracy:

**91.6%**

Classification Report and Confusion Matrix were generated for model evaluation.

---

## 💻 Streamlit Application

The project includes a Streamlit web application where users can:

- Enter a product review
- Predict sentiment instantly
- Display Positive, Neutral, or Negative output

---

## 📸 Project Screenshots

### Home Page

![Home](screenshots/HomePage.png)

### Positive Prediction

![Positive](screenshots/Positive_Output.png)

### Negative Prediction

![Negative](screenshots/Negative_Output.png)

### Neutral Prediction

![Neutral](screenshots/Neutral_Output.png)

---

## 📂 Project Structure

```
Product-Reviews-Sentiment-Analysis/

│── Dataset/

│── models/

│── screenshots/

│── src/

│── app.py

│── README.md

│── requirements.txt
```

---

## ▶️ How to Run

Install dependencies

```
pip install -r requirements.txt
```

Run the Streamlit app

```
python -m streamlit run app.py
```

---

## 🚀 Future Improvements

- Improve Neutral sentiment prediction
- Use Deep Learning models (LSTM/BERT)
- Add product-wise sentiment visualization
- Deploy on Streamlit Cloud

---

## 👩‍💻 Developed By

**Bhoomi Srivastava**

B.Tech (Artificial Intelligence & Machine Learning)

IILM University, Greater Noida