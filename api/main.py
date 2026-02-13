from fastapi import FastAPI
from fastapi.responses import RedirectResponse
from pydantic import BaseModel
import joblib
import re

app = FastAPI()

model = joblib.load("A:\\ecommerce_sentiment_project\\model\\model.pkl")
vectorizer = joblib.load("A:\\ecommerce_sentiment_project\\model\\vectorizer.pkl")

class ReviewInput(BaseModel):
    review: str

def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-zA-Z ]", "", text)
    return text

@app.post("/predict")
def predict_sentiment(input: ReviewInput):
    
    cleaned = clean_text(input.review)
    vectorized = vectorizer.transform([cleaned])
    
    proba = model.predict_proba(vectorized)[0]
    prediction = model.classes_[proba.argmax()]
    confidence = proba.max()

    # Neutral threshold
    if confidence < 0.75:
        prediction = "neutral"

    return {
        "sentiment": prediction,
        "confidence": round(float(confidence), 3)
    }


@app.get("/")
def root():
    return RedirectResponse(url="/docs")