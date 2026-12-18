""" Train and evaluate an SMS spam classifier
Run from the project root: python src/train.py
"""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

DATA_PATH = Path("data/SMSSpamCollection")
MODEL_PATH = Path("models/spam_model.joblib")

def load_data(path):
    # reading file
    df = pd.read_csv(path, sep="\t", header=None, names=["labels", "text"])

    # y: ham-> "0" and spam -> "1"
    df["y"] = df["labels"].map({"ham": 0, "spam": 1})

    return df

def build_pipeline(model_name):

    clf = None

    # Naive Bayes
    if model_name == "nb":
        clf = MultinomialNB()

    if model_name == "logreg":
        clf = LogisticRegression(max_iter=1000)


    return Pipeline([
        ("tfidf", TfidfVectorizer(lowercase=True, stop_words="english")),
        ("clf", clf)
    ])

def evaluate(pipe, X_test, y_test):

    # predicting
    y_pred = pipe.predict(X_test)

    # classification report
    print(classification_report(y_test, y_pred, target_names=["ham", "spam"]))

    # confusion matrix
    print(confusion_matrix(y_test, y_pred))

    return f1_score(y_test, y_pred)


def main():

    df = load_data(DATA_PATH)

    X = df["text"]
    y = df["y"]

    # spliting data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, random_state=42, test_size=0.2, stratify=y
    )

    best_f1 = 0
    best_pipe = None
    best_name = None

    for name in ["nb", "logreg"]:
        print("===== " + name + " =====")
        pipe = build_pipeline(name)
        pipe.fit(X_train, y_train)
        f1 = evaluate(pipe, X_test, y_test)
        if f1 > best_f1:
            best_f1 = f1
            best_pipe = pipe
            best_name = name

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(best_pipe, MODEL_PATH)
    print(f"Best Model: {best_name}  (spam F1 = {best_f1:.3f})")

if __name__ == "__main__":
    main()