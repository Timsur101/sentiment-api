# sentiment-api

API для анализа тональности текста. Сделал как пет-проект чтобы попрактиковаться с HuggingFace и попробовать завернуть ML модель в REST API.

Работает на русском и английском.

## Что делает

Принимает текст, возвращает тональность: Positive / Negative / Neutral + уверенность модели.

Использую готовую модель с HuggingFace: `cardiffnlp/twitter-xlm-roberta-base-sentiment`

## Запуск

```bash
pip install -r requirements.txt
uvicorn main:app --reload
```

Swagger: http://localhost:8000/docs

## Через Docker

```bash
docker build -t sentiment-api .
docker run -p 8000:8000 sentiment-api
```

> Первый запуск дольше — модель скачивается (~1 GB)

## Примеры

```bash
# один текст
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "отличный сервис, всё понравилось"}'

# ответ
{"text": "отличный сервис, всё понравилось", "label": "Positive", "score": 0.97}
```

```bash
# несколько текстов сразу
curl -X POST http://localhost:8000/predict/batch \
  -H "Content-Type: application/json" \
  -d '{"texts": ["всё хорошо", "ужасно, не рекомендую"]}'
```

## Эндпоинты

```
GET  /                  - проверка что сервис живой
POST /predict           - анализ одного текста
POST /predict/batch     - анализ нескольких текстов (макс. 32)
```
