import streamlit as st
import joblib
import torch
import numpy as np
from transformers import AutoTokenizer, AutoModel

# -----------------------------
# LOAD MODELS
# -----------------------------
tfidf_vectorizer = joblib.load("tfidf.pkl")
tfidf_model = joblib.load("tfidf_model.pkl")
bert_model = joblib.load("bert_model.pkl")

# -----------------------------
# BERT SETUP
# -----------------------------
device = torch.device("cpu")

tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
bert_encoder = AutoModel.from_pretrained("bert-base-uncased")
bert_encoder.to(device)
bert_encoder.eval()

# -----------------------------
# BERT EMBEDDING FUNCTION
# -----------------------------
def get_bert_embedding(text):
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    ).to(device)

    with torch.no_grad():
        outputs = bert_encoder(**inputs)

    # CLS token embedding
    embedding = outputs.last_hidden_state[:, 0, :].detach().cpu().numpy()
    return embedding

# -----------------------------
# STREAMLIT UI
# -----------------------------
st.set_page_config(page_title="Fake News Detector", layout="centered")

st.title("📰 Fake News Detection System (TF-IDF + BERT)")

text = st.text_area("Enter News Article")

mode = st.radio(
    "Select Model",
    ["TF-IDF Model", "BERT Model", "HYBRID Model"]
)

# -----------------------------
# PREDICTION FUNCTION
# -----------------------------
def predict_news(text, mode):

    # TF-IDF prediction
    tfidf_vec = tfidf_vectorizer.transform([text])
    tfidf_pred = tfidf_model.predict_proba(tfidf_vec)[0][1]

    # BERT prediction
    bert_vec = get_bert_embedding(text)
    bert_pred = bert_model.predict_proba(bert_vec)[0][1]

    # Final decision logic
    if mode == "TF-IDF Model":
        final_score = tfidf_pred

    elif mode == "BERT Model":
        final_score = bert_pred

    else:
        # Hybrid (weighted average)
        final_score = 0.3 * tfidf_pred + 0.7 * bert_pred

    label = "🟢 REAL NEWS" if final_score >= 0.5 else "🔴 FAKE NEWS"
    confidence = round(final_score * 100, 2)

    return label, confidence

# -----------------------------
# RUN APP
# -----------------------------
if st.button("Predict"):
    if text.strip() == "":
        st.warning("Please enter some news text!")
    else:
        label, confidence = predict_news(text, mode)
        st.subheader(label)
        st.write(f"Confidence: {confidence}%")