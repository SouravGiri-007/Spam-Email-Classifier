# 📧 AI-Based Spam Email Classification System

A simple, beginner-friendly Natural Language Processing (NLP) project that classifies
emails and SMS messages as **Spam** or **Not Spam** using Machine Learning.

The project uses **TF-IDF** for text feature extraction and **Multinomial Naive Bayes**
for classification, with a lightweight **Streamlit** web interface for live predictions.

> Built as an Artificial Intelligence Internship project. The pipeline is deliberately
> simple and readable: no deep learning, no external APIs and no database.

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Demo Features](#-demo-features)
- [Project Structure](#-project-structure)
- [Dataset](#-dataset)
- [How It Works](#-how-it-works)
- [Model Evaluation](#-model-evaluation)
- [Sample Predictions](#-sample-predictions)
- [Installation](#-installation)
- [Usage](#-usage)
- [Limitations & Future Improvements](#-limitations--future-improvements)
- [Attribution & License](#-attribution--license)

---

## 🔍 Overview

Spam messages are unwanted bulk messages that try to trick recipients (fake prizes,
urgent account warnings, phishing links, etc.). This project trains a supervised
classifier to recognise the language patterns typical of spam.

**Core technologies:**

| Layer | Technology |
| --- | --- |
| Language | Python |
| Data handling | Pandas, NumPy |
| NLP preprocessing | NLTK |
| Feature extraction | Scikit-learn `TfidfVectorizer` |
| Model | Scikit-learn `MultinomialNB` |
| Model persistence | Joblib |
| User interface | Streamlit |

---

## ✨ Demo Features

- Loads and cleans a real SMS/email spam dataset (`Model/spam.csv`)
- Full text preprocessing pipeline:
  - Lowercasing
  - Removal of URLs, punctuation, numbers and other non-letter characters
  - Tokenization with `nltk.word_tokenize`
  - Stop-word removal with NLTK's English stop-word list
  - Stemming with NLTK's `PorterStemmer`
- TF-IDF feature extraction (unigrams + bigrams, top 3,000 features)
- Multinomial Naive Bayes classifier trained with an 80/20 stratified train-test split
- Evaluation with accuracy, precision, recall, F1-score, confusion matrix and a full classification report
- Saved trained model and vectorizer (no need to retrain before predicting)
- Streamlit web app where a user can paste any email/message and get an instant prediction
  with a spam probability score and a view of the cleaned text

---

## 📁 Project Structure

```
Spam Email Classifier/
├── App/
│   └── app.py                  # Streamlit web app (user interface)
├── Model/
│   ├── spam.csv                # Dataset (label + message columns)
│   ├── text_preprocessing.py   # Shared text cleaning function
│   ├── train_model.py          # Training + evaluation script
│   ├── spam_model.pkl          # Trained Multinomial Naive Bayes model
│   ├── tfidf_vectorizer.pkl    # Fitted TF-IDF vectorizer
│   ├── metrics.json            # Evaluation metrics (used by the app sidebar)
│   └── evaluation_results.txt  # Full evaluation report from the last training run
├── requirements.txt            # Python dependencies
├── .gitignore
└── README.md
```

**Why `text_preprocessing.py` is shared:** the model must see new messages in exactly
the same format as the training data. Both `train_model.py` and `app.py` import the
same `clean_text()` function.

---

## 📚 Dataset

**SMS Spam Collection v.1** — UCI Machine Learning Repository  
Source: <https://archive.ics.uci.edu/dataset/228/sms+spam+collection>  
(A popular copy is also available on Kaggle as *SMS Spam Collection Dataset*.)

The file `Model/spam.csv` has two columns:

| Column | Meaning |
| --- | --- |
| `label` | `ham` (legitimate / not spam) or `spam` |
| `message` | The raw SMS/email message text |

**Dataset statistics after loading and cleaning:**

| Item | Count |
| --- | --- |
| Total rows in source file | 5,574 |
| Duplicate messages removed | 403 |
| Unique messages used | 5,171 |
| Not Spam (`ham`) | 4,518 (87.4%) |
| Spam | 653 (12.6%) |

**Preprocessing applied while loading:**
- Only the `label` and `message` columns are kept
- Missing values are dropped
- Labels are normalised to lowercase and only `ham` / `spam` rows are kept
- Exact duplicate messages are removed
- Labels are encoded for the model: `ham → 0`, `spam → 1`

---

## ⚙️ How It Works

1. **Load the dataset** from `Model/spam.csv`.
2. **Clean the text** with `clean_text()` in `Model/text_preprocessing.py`:
   - `"Congratulations! You won a FREE £1000 gift card. Call now to claim!"`
   - becomes `"congratul free gift card call claim"` (stemmed and stop words removed).
3. **Split** the cleaned data into 80% training and 20% testing sets, stratified by
   label, with `random_state=42` for reproducibility.
4. **Vectorize** the text with `TfidfVectorizer(max_features=3000, ngram_range=(1, 2))`.
   The vectorizer learns the vocabulary on the training set only and is then applied
   to the test set.
5. **Train** `MultinomialNB()` on the TF-IDF features.
6. **Evaluate** on the held-out test set.

### Why these choices?

- **TF-IDF** converts text into numbers by weighting words that are informative in a
  message but rare across the whole dataset.
- **Multinomial Naive Bayes** is fast, works very well on word-count/TF-IDF features,
  and is the classic baseline for spam filtering.
- **Stratified split** keeps the spam/not-spam ratio the same in both sets.

---

## 📊 Model Evaluation

Results from the latest training run (`python Model/train_model.py`), stored in
`Model/evaluation_results.txt` and `Model/metrics.json`:

| Metric | Score |
| --- | --- |
| Accuracy | **0.9720** (97.20%) |
| Precision | **0.9904** |
| Recall | **0.7863** |
| F1-score | **0.8766** |

**Test set:** 1,035 messages (904 not spam, 131 spam)  
**Training set:** 4,136 messages

**Confusion matrix (rows = actual, columns = predicted):**

| | Predicted Not Spam | Predicted Spam |
| --- | ---: | ---: |
| **Actual Not Spam** | 903 | 1 |
| **Actual Spam** | 28 | 103 |

**Classification report:**

```
                precision    recall  f1-score   support

Not Spam (ham)       0.97      1.00      0.98       904
          Spam       0.99      0.79      0.88       131

      accuracy                           0.97      1035
     macro avg       0.98      0.89      0.93      1035
  weighted avg       0.97      0.97      0.97      1035
```

**Reading the numbers:** the model catches almost every legitimate message (only 1
false alarm out of 904), and when it flags a message as spam it is right about 99% of
the time. It misses roughly 21% of actual spam messages (28 out of 131), which is the
main area for improvement — see [Limitations](#-limitations--future-improvements).

---

## 🧪 Sample Predictions

The training script prints these sanity-check predictions at the end of each run.
The Streamlit app returns results from the same saved model:

| Message | Prediction | Spam probability |
| --- | --- | --- |
| "Congratulations! You have won a FREE £1000 gift card. Call now to claim your prize!" | SPAM | 94.45% |
| "Hi, are we still meeting for lunch tomorrow at 1pm?" | NOT SPAM | 0.79% |
| "URGENT! Your account has been selected for a cash reward. Text WIN to 80086 now!" | SPAM | 88.44% |
| "Please find attached the meeting minutes from this morning." | NOT SPAM | 2.65% |
| "You have been selected for a free iPhone. Click the link to claim now!!!" | SPAM | 83.53% |
| "Hey, can you pick up some milk on your way home?" | NOT SPAM | 0.88% |

---

## 🛠 Installation

**Requirements:** Python 3.10 or newer (tested with Python 3.13).

```bash
# 1. Clone or download this project, then open a terminal in the project folder
cd "Spam Email Classifier"

# 2. (Recommended) Create and activate a virtual environment
python -m venv venv

# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

The NLTK packages needed by the project (`stopwords`, `punkt`, `punkt_tab`) are
downloaded automatically the first time `text_preprocessing.py` is imported. If you
are offline and they are missing, run:

```bash
python -c "import nltk; [nltk.download(p) for p in ('stopwords', 'punkt', 'punkt_tab')]"
```

---

## 🚀 Usage

### 1. Train and evaluate the model (optional — a trained model is included)

```bash
python Model/train_model.py
```

This will:

- print dataset statistics and preprocessing examples
- train and evaluate the model
- overwrite `Model/spam_model.pkl`, `Model/tfidf_vectorizer.pkl`,
  `Model/metrics.json` and `Model/evaluation_results.txt`
- print sample predictions

The whole run takes only a few seconds on a normal laptop.

### 2. Run the Streamlit web app

```bash
streamlit run App/app.py
```

Open the local URL shown in the terminal (usually <http://localhost:8501>).

**Using the app:**

1. Paste an email or SMS message into the text box (or pick one of the sample
   messages in the sidebar).
2. Click **Classify Message**.
3. The result appears below:
   - 🚨 **SPAM** or ✅ **NOT SPAM**
   - the model's spam probability and a progress bar
   - an expandable panel showing the cleaned text the model actually saw
4. Use **Clear** to reset the input and result.

The sidebar also shows the model type and the test-set metrics loaded from
`Model/metrics.json`.

---

## ⚠️ Limitations & Future Improvements

**Limitations**

- The dataset is mostly SMS messages (plus some email spam) written mostly in
  English; very long formal emails or other languages may be misclassified.
- Recall on spam is about 79%, so some spam messages are missed. This is partly
  because stop words and numbers are stripped (numbers such as short codes and
  amounts are often a spam signal).
- Naive Bayes assumes words are independent, which is not true for real language.
- The probability score is the model's confidence, not a guarantee of correctness.

**Simple next steps (still beginner-friendly)**

- Tune preprocessing (e.g. keep numbers or try stemming off) and compare results.
- Try other classic classifiers such as Logistic Regression, Linear SVM or
  Random Forest and compare their metrics.
- Use `GridSearchCV` to tune `TfidfVectorizer` and `MultinomialNB` parameters.
- Replace the SMS dataset with a larger email-only spam dataset (e.g. Enron spam).

---

## 📝 Attribution & License

**Reference project (structure and feature inspiration):**
[rajuzumaki2207/SMS_EMAIL_SPAM_Detector_web_app](https://github.com/rajuzumaki2207/SMS_EMAIL_SPAM_Detector_web_app)
— a Streamlit SMS/email spam detector with `App/` and `Model/` folders, a Kaggle
SMS spam dataset, text cleaning, multiple classifiers and a live prediction app.
This repository reimplements the same idea with independently written code using
TF-IDF + Multinomial Naive Bayes.

**Dataset:**

> Almeida, T. A., Gómez Hidalgo, J. M., & Yamakami, A. (2011). *Contributions to the
> Study of SMS Spam Filtering: New Collection and Results.* Proceedings of the 2011
> ACM Symposium on Document Engineering (DocEng'11), Mountain View, CA, USA.
>
> SMS Spam Collection [Dataset]. UCI Machine Learning Repository.
> <https://doi.org/10.24432/C5FQ5T> — licensed under CC BY 4.0.

The dataset file is redistributed here unmodified apart from converting it from
tab-separated text into CSV with `label,message` column headers.

**Code license:** no license has been chosen yet for this repository. Add one
(e.g. MIT) before publishing it publicly, and keep the dataset attribution above.
