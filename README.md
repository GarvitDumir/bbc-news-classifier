
# BBC News Classifier 📰

An NLP-based multiclass news classification application
that predicts the category of a news article using
Machine Learning.

## 🚀 Live Demo
[Try BBC News Classifier](https://bbc-news-classifier-kb83jqyz9hjrewfnbdecq9.streamlit.app/)

## 📌 Project Overview

This project classifies news articles into five categories:

- Business
- Entertainment
- Politics
- Sport
- Tech

## 🛠️ Tech Stack

- Python
- Pandas
- Scikit-learn
- NLP
- CountVectorizer (Bag of Words)
- Multinomial Naive Bayes
- Streamlit
- Joblib

## ⚙️ Workflow

1. Dataset exploration and EDA
2. Text preprocessing
3. Feature extraction using Bag of Words
4. Training Multinomial Naive Bayes
5. Model evaluation
6. Model serialization using Joblib
7. Deployment using Streamlit

## 📊 Model Performance

- Model: Multinomial Naive Bayes
- Feature Extraction: CountVectorizer
- Test Accuracy: 96.4%

## 💻 Run Locally

Clone the repository:

git clone YOUR_GITHUB_REPOSITORY_URL

Install dependencies:

pip install -r requirements.txt

Run the application:

streamlit run app.py

## 📁 Project Structure

- app.py: Streamlit application
- mnb_model.pkl: Trained classification model
- bow_vectorizer.pkl: Fitted Bag of Words vectorizer
- class_names.json: Category mapping
- requirements.txt: Dependencies

## 👨‍💻 Author

Garvit Dumir
