
import streamlit as st
import joblib
import json
import re
import string

# Load saved files
model = joblib.load("mnb_model.pkl")
vectorizer = joblib.load("bow_vectorizer.pkl")

with open("class_names.json", "r") as f:
    class_names = json.load(f)


# Preprocessing
def preprocess(text):
    text = text.lower()
    text = text.translate(
        str.maketrans('', '', string.punctuation)
    )
    text = re.sub(r'\s+', ' ', text).strip()
    return text


# Streamlit UI
st.set_page_config(
    page_title="BBC News Classifier",
    page_icon="📰",
    layout="centered"
)

st.title("📰 BBC News Classifier")
st.write("Classify news articles into five categories using Machine Learning.")

st.divider()

news = st.text_area(
    "Enter your news article:",
    height=250,
    placeholder="Paste your news article here..."
)

if st.button("Classify News", type="primary"):

    if not news.strip():
        st.warning("Please enter some text.")

    else:
        cleaned_text = preprocess(news)

        vectorized_text = vectorizer.transform([cleaned_text])

        prediction = model.predict(vectorized_text)[0]

        category = class_names[str(int(prediction))]

        st.success(f"Predicted Category: {category}")

        probabilities = model.predict_proba(vectorized_text)[0]

        st.metric(
            "Prediction Confidence",
            f"{max(probabilities) * 100:.2f}%"
        )

        st.subheader("Category-wise probabilities")

        for label, probability in zip(
            model.classes_, probabilities
        ):
            category_name = class_names[str(int(label))]

            st.write(f"**{category_name}**")
            st.progress(float(probability))
            st.caption(f"{probability * 100:.2f}%")
