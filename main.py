from fastapi import FastAPI
from pydantic import BaseModel
from transformers import pipeline

app = FastAPI(title="Sentiment API")

# загружаем модель один раз при старте
# использую multilingual модель чтобы работало и на русском
print("Загружаю модель...")
classifier = pipeline("sentiment-analysis", model="cardiffnlp/twitter-xlm-roberta-base-sentiment")
print("Модель загружена!")


class TextIn(BaseModel):
    text: str


class TextListIn(BaseModel):
    texts: list[str]


@app.get("/")
def root():
    return {"message": "Sentiment API работает. Используй /docs для документации"}


@app.post("/predict")
def predict(data: TextIn):
    result = classifier(data.text)[0]

    return {
        "text": data.text,
        "label": result["label"],
        "score": round(result["score"], 4)
    }


@app.post("/predict/batch")
def predict_batch(data: TextListIn):
    if len(data.texts) > 32:
        return {"error": "Максимум 32 текста за раз"}

    results = classifier(data.texts)

    output = []
    for text, res in zip(data.texts, results):
        output.append({
            "text": text,
            "label": res["label"],
            "score": round(res["score"], 4)
        })

    return output
