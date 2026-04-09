from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
import joblib
import re

app = FastAPI(title="Spam Classifier")

model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

# 1. Modèle Pydantic (mieux que dict brut)
class Message(BaseModel):
    text: str

# 2. Nettoyage (même que train.py)
def clean_text(text):
    text = text.lower()
    text = re.sub(r'\W', ' ', text)
    return text

# 3. Page d'accueil lisible
@app.get("/", response_class=HTMLResponse)
def home():
    return """
    <h2>Spam Classifier API</h2>
    <a href="/docs">→ Ouvrir Swagger UI</a>
    """

# 4. Predict amélioré
@app.post("/predict")
def predict(message: Message):
    cleaned = clean_text(message.text)
    vec = vectorizer.transform([cleaned])
    prediction = model.predict(vec)[0]
    proba = model.predict_proba(vec)[0]
    return {
        "prediction": int(prediction),
        "label": "SPAM" if prediction == 1 else "HAM",
        "spam_probability": round(float(proba[1]) * 100, 2)
    }