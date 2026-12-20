"""Train and evaluate the Spam Email Classification model.

Pipeline:
    raw message -> clean_text() -> TF-IDF features -> Multinomial Naive Bayes

Run from the project root:
    python Model/train_model.py
"""

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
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

from text_preprocessing import clean_text

# ---------------------------------------------------------------------------
# Paths and settings
# ---------------------------------------------------------------------------
MODEL_DIR = Path(__file__).resolve().parent
DATA_FILE = MODEL_DIR / "spam.csv"
MODEL_FILE = MODEL_DIR / "spam_model.pkl"
VECTORIZER_FILE = MODEL_DIR / "tfidf_vectorizer.pkl"
METRICS_FILE = MODEL_DIR / "metrics.json"
RESULTS_FILE = MODEL_DIR / "evaluation_results.txt"

RANDOM_STATE = 42
TEST_SIZE = 0.2
MAX_FEATURES = 3000

# A few messages used to sanity-check the saved model after training.
SAMPLE_MESSAGES = [
    "Congratulations! You have won a FREE £1000 gift card. Call now to claim your prize!",
    "Hi, are we still meeting for lunch tomorrow at 1pm?",
    "URGENT! Your account has been selected for a cash reward. Text WIN to 80086 now!",
    "Please find attached the meeting minutes from this morning.",
    "You have been selected for a free iPhone. Click the link to claim now!!!",
    "Hey, can you pick up some milk on your way home?",
]


def load_data():
    """Load the dataset, keep the useful columns and clean up messy rows."""
    try:
        data = pd.read_csv(DATA_FILE, encoding="utf-8")
    except UnicodeDecodeError:
        # The Kaggle version of this dataset is saved in latin-1.
        data = pd.read_csv(DATA_FILE, encoding="latin-1")

    # The dataset has label ("ham"/"spam") and message columns.
    data = data[["label", "message"]].dropna()
    data["label"] = data["label"].astype(str).str.strip().str.lower()
    data = data[data["label"].isin(["ham", "spam"])]
    data = data.drop_duplicates(subset="message").reset_index(drop=True)

    # Model needs numbers: ham (not spam) = 0, spam = 1
    data["label"] = data["label"].map({"ham": 0, "spam": 1})
    return data


def main():
    print("=" * 70)
    print("SPAM EMAIL CLASSIFICATION - MODEL TRAINING")
    print("=" * 70)

    # ------------------------------------------------------------------
    # 1. Load the dataset
    # ------------------------------------------------------------------
    data = load_data()
    total = len(data)
    spam_count = int(data["label"].sum())
    ham_count = total - spam_count

    print(f"\n[1] Dataset loaded: {total} unique messages")
    print(f"    Not Spam (ham): {ham_count} ({ham_count / total:.1%})")
    print(f"    Spam:           {spam_count} ({spam_count / total:.1%})")

    # ------------------------------------------------------------------
    # 2. Clean the text
    # ------------------------------------------------------------------
    print("\n[2] Cleaning text (lowercase, tokenize, remove stop words, stem)...")
    data["clean_message"] = data["message"].apply(clean_text)
    print(f"    Example before: {data['message'].iloc[0][:70]}")
    print(f"    Example after:  {data['clean_message'].iloc[0][:70]}")

    # ------------------------------------------------------------------
    # 3. Split into training and testing sets
    # ------------------------------------------------------------------
    X_train_text, X_test_text, y_train, y_test = train_test_split(
        data["clean_message"],
        data["label"],
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=data["label"],
    )
    print(f"\n[3] Train/test split (80/20, stratified, random_state={RANDOM_STATE})")
    print(f"    Training messages: {len(X_train_text)}")
    print(f"    Testing messages:  {len(X_test_text)}")

    # ------------------------------------------------------------------
    # 4. Feature extraction with TF-IDF
    # ------------------------------------------------------------------
    print(f"\n[4] Extracting TF-IDF features (max_features={MAX_FEATURES})...")
    vectorizer = TfidfVectorizer(max_features=MAX_FEATURES, ngram_range=(1, 2))
    X_train = vectorizer.fit_transform(X_train_text)
    X_test = vectorizer.transform(X_test_text)
    print(f"    TF-IDF matrix shape (train): {X_train.shape}")

    # ------------------------------------------------------------------
    # 5. Train the Multinomial Naive Bayes classifier
    # ------------------------------------------------------------------
    print("\n[5] Training Multinomial Naive Bayes...")
    model = MultinomialNB()
    model.fit(X_train, y_train)
    print("    Training complete.")

    # ------------------------------------------------------------------
    # 6. Evaluate on the test set
    # ------------------------------------------------------------------
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    matrix = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=["Not Spam (ham)", "Spam"])

    print("\n[6] Evaluation on the test set")
    print(f"    Accuracy:  {accuracy:.4f} ({accuracy:.2%})")
    print(f"    Precision: {precision:.4f}")
    print(f"    Recall:    {recall:.4f}")
    print(f"    F1-score:  {f1:.4f}")
    print("\n    Confusion Matrix (rows = actual, columns = predicted):")
    print(f"                    Predicted Not Spam   Predicted Spam")
    print(f"    Actual Not Spam      {matrix[0][0]:>5}            {matrix[0][1]:>5}")
    print(f"    Actual Spam          {matrix[1][0]:>5}            {matrix[1][1]:>5}")
    print("\n    Classification Report:")
    for line in report.strip().splitlines():
        print("    " + line)

    # ------------------------------------------------------------------
    # 7. Save the trained model, vectorizer and evaluation results
    # ------------------------------------------------------------------
    joblib.dump(model, MODEL_FILE)
    joblib.dump(vectorizer, VECTORIZER_FILE)

    metrics = {
        "dataset": {
            "total_messages": total,
            "spam_messages": spam_count,
            "not_spam_messages": ham_count,
        },
        "split": {
            "test_size": TEST_SIZE,
            "random_state": RANDOM_STATE,
            "train_messages": int(len(X_train_text)),
            "test_messages": int(len(X_test_text)),
        },
        "model": {
            "name": "Multinomial Naive Bayes",
            "vectorizer": "TF-IDF",
            "max_features": MAX_FEATURES,
            "ngram_range": [1, 2],
        },
        "metrics": {
            "accuracy": round(float(accuracy), 4),
            "precision": round(float(precision), 4),
            "recall": round(float(recall), 4),
            "f1_score": round(float(f1), 4),
        },
        "confusion_matrix": {
            "true_not_spam": int(matrix[0][0]),
            "false_spam": int(matrix[0][1]),
            "false_not_spam": int(matrix[1][0]),
            "true_spam": int(matrix[1][1]),
        },
    }
    METRICS_FILE.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    results_text = f"""SPAM EMAIL CLASSIFICATION - EVALUATION RESULTS
===============================================

Dataset
-------
Total unique messages: {total}
Not Spam (ham):        {ham_count}
Spam:                  {spam_count}

Train/test split
----------------
Test size:      {TEST_SIZE} (80/20 split)
Random state:   {RANDOM_STATE}
Training rows:  {len(X_train_text)}
Testing rows:   {len(X_test_text)}

Model
-----
Vectorizer:     TF-IDF (max_features={MAX_FEATURES}, ngram_range=(1, 2))
Classifier:     Multinomial Naive Bayes

Metrics (test set)
------------------
Accuracy:  {accuracy:.4f} ({accuracy:.2%})
Precision: {precision:.4f}
Recall:    {recall:.4f}
F1-score:  {f1:.4f}

Confusion Matrix
----------------
                     Predicted Not Spam   Predicted Spam
Actual Not Spam        {matrix[0][0]:>5}              {matrix[0][1]:>5}
Actual Spam            {matrix[1][0]:>5}              {matrix[1][1]:>5}

Classification Report
---------------------
{report}
"""
    RESULTS_FILE.write_text(results_text, encoding="utf-8")

    print(f"\n[7] Saved model      -> {MODEL_FILE.name}")
    print(f"    Saved vectorizer -> {VECTORIZER_FILE.name}")
    print(f"    Saved metrics    -> {METRICS_FILE.name}")
    print(f"    Saved report     -> {RESULTS_FILE.name}")

    # ------------------------------------------------------------------
    # 8. Quick sanity check with sample messages
    # ------------------------------------------------------------------
    print("\n[8] Sample predictions")
    cleaned_samples = [clean_text(message) for message in SAMPLE_MESSAGES]
    sample_vectors = vectorizer.transform(cleaned_samples)
    predictions = model.predict(sample_vectors)
    probabilities = model.predict_proba(sample_vectors)[:, 1]

    for message, prediction, probability in zip(SAMPLE_MESSAGES, predictions, probabilities):
        label = "SPAM" if prediction == 1 else "NOT SPAM"
        print(f"    [{label}] ({probability:.1%} spam) {message}")

    print("\nTraining finished successfully.")


if __name__ == "__main__":
    main()
