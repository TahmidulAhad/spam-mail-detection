"""
Spam Mail Detection — training script (classic ML, no deep learning).

Dataset : UCI SMS Spam Collection (cleaned copy in data/spam.csv)
Models  : Multinomial Naive Bayes (main), Logistic Regression, Linear SVM
Features: TF-IDF over the message text
Split   : stratified 80/20 train/test, random_state=42

Run from the project root:
    python src/train.py

Outputs:
    model/spam_model.pkl   (trained Naive Bayes model)
    model/tfidf.pkl        (fitted TF-IDF vectorizer)
    results/metrics.txt    (accuracy / precision / recall / F1 + confusion matrix)
"""

import os

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(ROOT, "data", "spam.csv")
MODEL_DIR = os.path.join(ROOT, "model")
RESULTS_DIR = os.path.join(ROOT, "results")


def evaluate(name, model, X_test, y_test):
    y_pred = model.predict(X_test)
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, pos_label="spam"),
        "recall": recall_score(y_test, y_pred, pos_label="spam"),
        "f1": f1_score(y_test, y_pred, pos_label="spam"),
    }
    cm = confusion_matrix(y_test, y_pred, labels=["ham", "spam"])
    print(f"\n=== {name} ===")
    print(f"Accuracy : {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}  (spam)")
    print(f"Recall   : {metrics['recall']:.4f}  (spam)")
    print(f"F1-score : {metrics['f1']:.4f}  (spam)")
    print("Confusion matrix [[TN, FP], [FN, TP]] (rows: true ham/spam):")
    print(cm)
    return metrics, cm


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    df = pd.read_csv(DATA_PATH)
    print(f"Loaded {len(df)} messages "
          f"(ham: {(df['label'] == 'ham').sum()}, "
          f"spam: {(df['label'] == 'spam').sum()})")

    X = df["message"].astype(str)
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"Train: {len(X_train)} | Test: {len(X_test)}")

    # TF-IDF: word counts weighted by how rare the word is across messages.
    vectorizer = TfidfVectorizer(stop_words="english", max_features=5000)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    models = {
        "Multinomial Naive Bayes": MultinomialNB(),
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Linear SVM": LinearSVC(),
    }

    lines = [
        "Spam Mail Detection — results (test set, 20% of data)",
        f"Dataset: {len(df)} messages "
        f"(ham {(df['label'] == 'ham').sum()}, "
        f"spam {(df['label'] == 'spam').sum()}), "
        f"test size {len(X_test)}",
        "",
    ]

    best_name, best_f1, best_model = None, -1.0, None
    for name, model in models.items():
        model.fit(X_train_vec, y_train)
        metrics, cm = evaluate(name, model, X_test_vec, y_test)
        lines.append(f"{name}:")
        lines.append(f"  Accuracy : {metrics['accuracy']:.4f}")
        lines.append(f"  Precision: {metrics['precision']:.4f} (spam)")
        lines.append(f"  Recall   : {metrics['recall']:.4f} (spam)")
        lines.append(f"  F1-score : {metrics['f1']:.4f} (spam)")
        lines.append(f"  Confusion matrix [[TN, FP], [FN, TP]]: {cm.tolist()}")
        lines.append("")
        if metrics["f1"] > best_f1:
            best_name, best_f1, best_model = name, metrics["f1"], model

    # Save the MAIN model (Naive Bayes) + the vectorizer for predict.py.
    nb_model = models["Multinomial Naive Bayes"]
    joblib.dump(nb_model, os.path.join(MODEL_DIR, "spam_model.pkl"))
    joblib.dump(vectorizer, os.path.join(MODEL_DIR, "tfidf.pkl"))
    print(f"\nSaved main model (Naive Bayes) to model/spam_model.pkl")
    print(f"Saved TF-IDF vectorizer to model/tfidf.pkl")
    print(f"Best F1 on test set: {best_name} ({best_f1:.4f})")

    with open(os.path.join(RESULTS_DIR, "metrics.txt"), "w") as f:
        f.write("\n".join(lines))
    print("Saved metrics to results/metrics.txt")


if __name__ == "__main__":
    main()
