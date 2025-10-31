from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize

app = FastAPI(title="CustomerCareNLP")

# Load model and vectorizer
model = joblib.load('nlp_ticket_classifier.pkl')
vectorizer = joblib.load('tfidf_vectorizer.pkl')

# Pre-load NLTK
stop_words = set(stopwords.words('english'))
stemmer = PorterStemmer()

def clean_text(text):
    text = re.sub(r'http\S+|@\w+|#\w+', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = text.lower()
    words = word_tokenize(text)
    words = [stemmer.stem(w) for w in words if w not in stop_words and len(w) > 2]
    return ' '.join(words)

class Ticket(BaseModel):
    text: str

@app.post("/predict")
def predict(ticket: Ticket):
    cleaned = clean_text(ticket.text)
    tfidf = vectorizer.transform([cleaned])
    pred = model.predict(tfidf)[0]
    return {"category": pred}
