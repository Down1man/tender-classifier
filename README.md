# Tender Classifier — FastAPI + scikit-learn

A minimal, ready-to-run example of a classification service for tender / procurement announcements.
This project uses TF-IDF + Logistic Regression to classify documents into categories.

## Included

- `train.py` — script to train a classifier from a CSV (`text`,`label`) and save model artifacts.
- FastAPI app exposing `/train` and `/classify` endpoints.
- `requirements.txt`, `.env.example` and `Dockerfile`.
- Example of how to train locally and call the API.

## Quickstart (local)

1. Create virtualenv and install requirements:

```bash
python -m venv .venv
source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

2. Prepare a CSV file `data/train.csv` with columns `text` and `label`.

3. Train:

```bash
python train.py --data_path data/train.csv --model_dir ./models
```

This saves `models/tfidf.joblib` and `models/classifier.joblib`.

4. Run the API:

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8001
```

5. Endpoints

- `POST /classify` — JSON `{ "text": "..." }` returns predicted label and probabilities.
- `POST /train` — multipart upload `train.csv` to train on the server (simple convenience endpoint).

## Docker

```bash
docker build -t tender-classifier .
docker run -p 8001:8001 tender-classifier
```

## Notes

- This example uses a simple classical ML approach suitable for small datasets and quick demos.
- For better performance on complex language, replace with Transformer-based fine-tuning (HuggingFace).
