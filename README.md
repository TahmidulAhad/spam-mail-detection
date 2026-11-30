# Spam Mail Detection

A small machine-learning project that tells whether a message is **spam** or **ham** (not spam).
It uses classic ML only — no deep learning.

## How it works

1. **Text to numbers:** each message is turned into numbers with TF-IDF
   (words that appear often in a message but rarely in other messages get a high score).
2. **Train:** three models learn from labelled messages — Multinomial Naive Bayes
   (the main model), Logistic Regression, and Linear SVM.
3. **Predict:** a new message is checked against the trained model, which returns
   Spam/Ham plus a spam probability.

## Dataset

UCI **SMS Spam Collection** — 5,572 messages (ham 4,825 / spam 747).
After removing 403 duplicate messages, 5,169 remain (ham 4,516 / spam 653).
The cleaned copy is in `data/spam.csv`.

Source: https://archive.ics.uci.edu/dataset/228/sms+spam+collection

## Install and run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python src/train.py        # train all 3 models, save model + metrics
python src/predict.py "Congratulations! You have won a free prize, click here to claim"
```

Or run `predict.py` with no argument and type a message when asked.

## Results (test set: 1,034 messages, 20% of data)

| Model | Accuracy | Precision (spam) | Recall (spam) | F1 (spam) |
|---|---|---|---|---|
| Multinomial Naive Bayes | 0.9720 | 1.0000 | 0.7786 | 0.8755 |
| Logistic Regression | 0.9594 | 0.9785 | 0.6947 | 0.8125 |
| Linear SVM | 0.9778 | 0.9655 | 0.8550 | 0.9069 |

Full numbers (including confusion matrices) are in `results/metrics.txt`.

**What this means:** Naive Bayes never wrongly flags a normal message as spam
(precision 1.0000) but misses some spam (recall 0.7786). Linear SVM has the best
overall balance (F1 0.9069). Accuracy looks high for all models partly because
most messages are ham — so precision/recall/F1 on the spam class matter more.

## Project structure

```
spam-mail-detection/
├── data/
│   ├── spam.csv            # cleaned dataset (5,169 messages)
│   └── SMSSpamCollection   # original UCI file
├── src/
│   ├── train.py            # train + compare the 3 models
│   └── predict.py          # check one message
├── model/                # created by train.py (trained files, not committed)
│   ├── spam_model.pkl      # trained Naive Bayes model
│   └── tfidf.pkl           # fitted TF-IDF vectorizer
├── results/
│   └── metrics.txt         # accuracy / precision / recall / F1 / confusion matrix
├── requirements.txt
└── README.md
```

## Example

```text
$ python src/predict.py "WINNER! You have been selected to receive a free cash prize, text WIN to 87121 now"
Message : WINNER! You have been selected to receive a free cash prize, text WIN to 87121 now
Result  : SPAM
Spam probability: 94.32%
```
