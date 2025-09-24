import argparse
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import joblib
from pathlib import Path

def train(data_path: str, model_dir: str):
    df = pd.read_csv(data_path)
    if 'text' not in df.columns or 'label' not in df.columns:
        raise ValueError("CSV must contain 'text' and 'label' columns")
    X = df['text'].astype(str).fillna('')
    y = df['label'].astype(str).fillna('')

    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.15, random_state=42, stratify=y)
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(max_features=20000, ngram_range=(1,2))),
        ('clf', LogisticRegression(max_iter=1000))
    ])
    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_val)
    print(classification_report(y_val, preds))

    Path(model_dir).mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, Path(model_dir) / 'pipeline.joblib')
    print(f"Saved pipeline to {Path(model_dir) / 'pipeline.joblib'}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_path', required=True)
    parser.add_argument('--model_dir', default='./models')
    args = parser.parse_args()
    train(args.data_path, args.model_dir)
