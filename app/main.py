from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
import joblib
from pathlib import Path
import pandas as pd
import io
import os

app = FastAPI(title='Tender Classifier')

MODEL_DIR = Path(os.getenv('MODEL_DIR', './models'))
PIPELINE_PATH = MODEL_DIR / 'pipeline.joblib'

def load_pipeline():
    if PIPELINE_PATH.exists():
        return joblib.load(PIPELINE_PATH)
    return None

@app.post('/train')
async def train_endpoint(file: UploadFile = File(...)):
    # accept CSV upload and train on it
    content = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(content))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f'Invalid CSV: {e}')
    if 'text' not in df.columns or 'label' not in df.columns:
        raise HTTPException(status_code=400, detail="CSV must contain 'text' and 'label' columns")
    data_path = MODEL_DIR / 'upload_train.csv'
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(data_path, index=False)
    # run training (synchronous, for demo)
    import subprocess, sys
    subprocess.check_call([sys.executable, 'train.py', '--data_path', str(data_path), '--model_dir', str(MODEL_DIR)])
    return {'status': 'trained', 'model_path': str(PIPELINE_PATH)}

class ClassifyRequest(BaseModel):
    text: str

@app.post('/classify')
async def classify(req: ClassifyRequest):
    pipeline = load_pipeline()
    if pipeline is None:
        raise HTTPException(status_code=400, detail='Model not found. Train first.')
    probs = pipeline.predict_proba([req.text])[0]
    labels = pipeline.classes_.tolist()
    pred = pipeline.predict([req.text])[0]
    return {'prediction': pred, 'labels': labels, 'probabilities': probs.tolist()}
