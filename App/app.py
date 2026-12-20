"""Streamlit web app for the Spam Email Classifier.

Run from the project root:
    streamlit run App/app.py
"""

import json
import sys
from pathlib import Path

import joblib
import streamlit as st

# Make the shared preprocessing module importable from the Model folder.
MODEL_DIR = Path(__file__).resolve().parent.parent / "Model"
sys.path.insert(0, str(MODEL_DIR))

from text_preprocessing import clean_text  # noqa: E402

MODEL_FILE = MODEL_DIR / "spam_model.pkl"
VECTORIZER_FILE = MODEL_DIR / "tfidf_vectorizer.pkl"
METRICS_FILE = MODEL_DIR / "metrics.json"

SAMPLE_MESSAGES = {
    "Spam example (prize)": (
        "Congratulations! You have won a FREE £1000 gift card. "
        "Call 09061701461 now to claim your prize before it expires!"
    ),
    "Spam example (account)": (
        "URGENT! Your account has been selected for a cash reward. "
        "Text WIN to 80086 to claim now. Limited offer!"
    ),
    "Normal message (work)": (
        "Hi team, the project meeting has been moved to 3pm tomorrow. "
        "Please bring the updated report."
    ),
    "Normal message (friend)": (
        "Hey, are we still meeting for lunch tomorrow? Let me know what time works for you."
    ),
}


st.set_page_config(
    page_title="Spam Email Classifier",
    page_icon="📧",
    layout="centered",
)


@st.cache_resource
def load_model():
    """Load the trained model and TF-IDF vectorizer once per session."""
    model = joblib.load(MODEL_FILE)
    vectorizer = joblib.load(VECTORIZER_FILE)
    return model, vectorizer


def load_metrics():
    """Load the evaluation metrics produced by the training script."""
    if METRICS_FILE.exists():
        return json.loads(METRICS_FILE.read_text(encoding="utf-8"))
    return None


def classify_message(message, model, vectorizer):
    """Clean the message, vectorize it and return the prediction."""
    cleaned = clean_text(message)
    vector = vectorizer.transform([cleaned])
    prediction = model.predict(vector)[0]
    spam_probability = model.predict_proba(vector)[0][1]
    return prediction, spam_probability, cleaned


def load_sample(sample_text):
    """Fill the text box with a sample message (used as a button callback)."""
    st.session_state["message_input"] = sample_text
    st.session_state.pop("result", None)


def clear_message():
    """Reset the text box and remove the previous result."""
    st.session_state["message_input"] = ""
    st.session_state.pop("result", None)


# ---------------------------------------------------------------------------
# Sidebar: model information
# ---------------------------------------------------------------------------
st.sidebar.title("📊 Model Information")
st.sidebar.markdown("**Classifier:** Multinomial Naive Bayes")
st.sidebar.markdown("**Features:** TF-IDF (1–2 word phrases)")

metrics = load_metrics()
if metrics:
    st.sidebar.markdown("---")
    st.sidebar.markdown("**Test-set performance**")
    scores = metrics["metrics"]
    st.sidebar.metric("Accuracy", f"{scores['accuracy']:.2%}")
    st.sidebar.metric("Precision", f"{scores['precision']:.2%}")
    st.sidebar.metric("Recall", f"{scores['recall']:.2%}")
    st.sidebar.metric("F1-score", f"{scores['f1_score']:.2%}")
    dataset = metrics["dataset"]
    st.sidebar.markdown("---")
    st.sidebar.caption(
        f"Trained on {dataset['total_messages']:,} messages "
        f"({dataset['spam_messages']:,} spam, {dataset['not_spam_messages']:,} not spam)."
    )

st.sidebar.markdown("---")
st.sidebar.markdown("**Try a sample message**")
for sample_name, sample_text in SAMPLE_MESSAGES.items():
    st.sidebar.button(
        sample_name,
        on_click=load_sample,
        args=(sample_text,),
        use_container_width=True,
    )


# ---------------------------------------------------------------------------
# Main page
# ---------------------------------------------------------------------------
st.title("📧 Spam Email Classifier")
st.write(
    "Paste an email or SMS message below. The model will analyse the text and "
    "classify it as **Spam** or **Not Spam**."
)

if not MODEL_FILE.exists() or not VECTORIZER_FILE.exists():
    st.error(
        "The trained model was not found. Please run the training script first:\n\n"
        "`python Model/train_model.py`"
    )
    st.stop()

try:
    model, vectorizer = load_model()
except Exception as error:  # noqa: BLE001
    st.error(
        "The model could not be loaded. Re-train it with "
        f"`python Model/train_model.py`.\n\nDetails: {error}"
    )
    st.stop()

message = st.text_area(
    "Email or message text",
    key="message_input",
    height=180,
    placeholder="Type or paste the email/message here...",
)

col1, col2 = st.columns([1, 1])
with col1:
    classify_clicked = st.button("🔍 Classify Message", type="primary", use_container_width=True)
with col2:
    st.button("🧹 Clear", on_click=clear_message, use_container_width=True)

if classify_clicked:
    if not message or not message.strip():
        st.warning("Please enter some text before classifying.")
    elif not clean_text(message).strip():
        st.warning(
            "No usable words were found in this message. "
            "Please enter a message with normal text."
        )
    else:
        prediction, spam_probability, cleaned = classify_message(
            message, model, vectorizer
        )
        st.session_state["result"] = {
            "prediction": int(prediction),
            "spam_probability": float(spam_probability),
            "cleaned": cleaned,
        }

result = st.session_state.get("result")
if result:
    st.markdown("### Prediction Result")
    if result["prediction"] == 1:
        st.error("🚨 **SPAM** — this message looks like spam.")
    else:
        st.success("✅ **NOT SPAM** — this message looks legitimate.")

    st.metric(
        "Spam probability",
        f"{result['spam_probability']:.2%}",
        help="Model confidence that the message is spam.",
    )
    st.progress(result["spam_probability"])

    with st.expander("See how the message was preprocessed"):
        st.write("The model does not read raw text. It sees the cleaned version below:")
        st.code(result["cleaned"] or "(no usable words)", language=None)

st.markdown("---")
st.caption(
    "AI-Based Spam Email Classification System · TF-IDF + Multinomial Naive Bayes · "
    "Built for an Artificial Intelligence internship project."
)
