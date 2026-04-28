from fastapi.testclient import TestClient
from unittest.mock import patch, MagicMock

# мокаем модель чтобы тесты не грузили реальный трансформер
mock_result = [{"label": "Positive", "score": 0.95}]
with patch("transformers.pipeline", return_value=MagicMock(return_value=mock_result)):
    from main import app

client = TestClient(app)


def test_root():
    r = client.get("/")
    assert r.status_code == 200


def test_predict():
    r = client.post("/predict", json={"text": "отличный продукт!"})
    assert r.status_code == 200
    assert "label" in r.json()
    assert "score" in r.json()


def test_predict_batch():
    r = client.post("/predict/batch", json={"texts": ["хорошо", "плохо"]})
    assert r.status_code == 200
    assert len(r.json()) == 2


def test_batch_limit():
    texts = ["текст"] * 33
    r = client.post("/predict/batch", json={"texts": texts})
    assert r.status_code == 200
    assert "error" in r.json()
