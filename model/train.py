import os
import pandas as pd
import re
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

# Path to IMDb dataset
IMDB_PATH = r"A:\ecommerce_sentiment_project\data\aclImdb\train"

data = []

# Load positive reviews
for file in os.listdir(os.path.join(IMDB_PATH, "pos")):
    with open(os.path.join(IMDB_PATH, "pos", file), encoding="utf-8") as f:
        data.append((f.read(), "positive"))

# Load negative reviews
for file in os.listdir(os.path.join(IMDB_PATH, "neg")):
    with open(os.path.join(IMDB_PATH, "neg", file), encoding="utf-8") as f:
        data.append((f.read(), "negative"))

df = pd.DataFrame(data, columns=["review", "sentiment"])

print("Total samples loaded:", len(df))

# Clean text
def clean_text(text):
    text = text.lower()
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"[^a-zA-Z ]", "", text)
    return text

df["clean_text"] = df["review"].apply(clean_text)

# Vectorization
vectorizer = TfidfVectorizer(max_features=5000)
X = vectorizer.fit_transform(df["clean_text"])
y = df["sentiment"]

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
print(classification_report(y_test, y_pred))

# Save model
model_dir = os.path.dirname(__file__)

joblib.dump(model, os.path.join(model_dir, "model.pkl"))
joblib.dump(vectorizer, os.path.join(model_dir, "vectorizer.pkl"))

print("Model trained and saved successfully.")
