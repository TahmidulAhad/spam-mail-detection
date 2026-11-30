"""
Spam Mail Detection — predict one message.

Usage (from the project root):
    python src/predict.py "Congratulations! You have won a free prize, click here to claim"
    python src/predict.py            (then type a message when asked)

Prints Spam or Ham, plus the spam probability from the Naive Bayes model.
"""

import os
import sys

import joblib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(ROOT, "model", "spam_model.pkl")
TFIDF_PATH = os.path.join(ROOT, "model", "tfidf.pkl")


def predict(text):
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(TFIDF_PATH)
    vec = vectorizer.transform([text])
    label = model.predict(vec)[0]
    # predict_proba columns follow model.classes_ order: ['ham', 'spam']
    proba = model.predict_proba(vec)[0]
    spam_prob = proba[list(model.classes_).index("spam")]
    return label, spam_prob


def main():
    if len(sys.argv) > 1:
        text = " ".join(sys.argv[1:])
    else:
        text = input("Type a message to check: ").strip()
    if not text:
        print("No message given.")
        return
    label, spam_prob = predict(text)
    print(f"Message : {text}")
    print(f"Result  : {'SPAM' if label == 'spam' else 'HAM (not spam)'}")
    print(f"Spam probability: {spam_prob:.2%}")


if __name__ == "__main__":
    main()
