import pandas as pd
import numpy as np
import torch
import joblib
from transformers import AutoTokenizer, AutoModel
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

# -------------------------
# LOAD DATA
# -------------------------
df = pd.read_csv("clean_news_dataset.csv")

# ⚡ IMPORTANT: reduce size for stability (change if needed)
df = df.sample(10000, random_state=42)

print("Dataset size:", df.shape)

# -------------------------
# DEVICE SETUP
# -------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# -------------------------
# LOAD BERT
# -------------------------
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
bert = AutoModel.from_pretrained("bert-base-uncased").to(device)
bert.eval()

# -------------------------
# FAST BATCH EMBEDDING
# -------------------------
def get_embeddings(texts, batch_size=32):
    embeddings = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]

        inputs = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors="pt"
        ).to(device)

        with torch.no_grad():
            outputs = bert(**inputs)

        batch_emb = outputs.last_hidden_state[:, 0, :].cpu().numpy()
        embeddings.append(batch_emb)

        print(f"Processed {i}/{len(texts)}")

    return np.vstack(embeddings)

# -------------------------
# GENERATE EMBEDDINGS
# -------------------------
print("Generating embeddings...")
X = get_embeddings(df["text"].tolist())
y = df["label"].values

print("Embedding shape:", X.shape)

# -------------------------
# TRAIN MODEL
# -------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

acc = model.score(X_test, y_test)
print("BERT Accuracy:", acc)

# -------------------------
# SAVE MODEL
# -------------------------
joblib.dump(model, "bert_model.pkl")
print("Saved bert_model.pkl")