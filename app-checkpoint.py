"""
BBC News Article Classifier - Streamlit Web Application
=======================================================
Loads the saved model and TF-IDF vectorizer (no retraining) and predicts the
category of a news article. Uses the SAME preprocessing function as training.

Run locally:   streamlit run app.py
"""

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from preprocessing import preprocess_text

# ---------------------------------------------------------------------------
# Paths and constants
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "best_model.pkl"
VECTORIZER_PATH = BASE_DIR / "models" / "tfidf_vectorizer.pkl"
INFO_PATH = BASE_DIR / "models" / "model_info.json"
RESULTS_PATH = BASE_DIR / "evaluation_results.csv"

DATASET_LINK = "https://www.kaggle.com/datasets/yufengdev/bbc-text-categorization"
MIN_WORDS_WARNING = 10

CATEGORY_INFO = {
    "business": ("💼", "Business", "Companies, markets, economy, trade and finance"),
    "entertainment": ("🎬", "Entertainment", "Films, music, celebrities, TV and awards"),
    "politics": ("🏛️", "Politics", "Government, elections, parties and policy"),
    "sport": ("⚽", "Sport", "Football, cricket, tennis, athletics and more"),
    "tech": ("💻", "Tech", "Computers, software, internet, mobile and gadgets"),
}

EXAMPLES = {
    "⚽ Sport": ("The England captain scored twice in the second half as the team won the match "
                 "3-1 and moved to the top of the league table. The coach praised his players "
                 "after the final whistle."),
    "🏛️ Politics": ("The prime minister told parliament that the government will introduce new "
                   "legislation before the next election. Opposition leaders criticised the "
                   "policy and called for a vote."),
    "💼 Business": ("Shares in the company rose sharply after it reported record annual profits. "
                   "Analysts said strong sales and lower costs helped the firm beat forecasts "
                   "as the stock market closed higher."),
    "💻 Tech": ("The new software update improves internet security and mobile battery life. "
               "Experts say the latest smartphone and computer technology will change how "
               "people use broadband."),
    "🎬 Entertainment": ("The film won the best actor award at the ceremony, and the singer "
                        "announced a new album and world tour. The movie has also topped the "
                        "box office this weekend."),
}

st.set_page_config(page_title="BBC News Article Classifier", page_icon="📰", layout="wide")


# ---------------------------------------------------------------------------
# Load saved model and vectorizer ONCE (cached) - no retraining
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading model...")
def load_artifacts():
    """Return (model, vectorizer, model_name). Raises a readable error if something is wrong."""
    missing = [p.name for p in (MODEL_PATH, VECTORIZER_PATH) if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing file(s): {', '.join(missing)} in the 'models' folder. "
            f"Run 'python train_model.py' first to create them."
        )
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    if not hasattr(model, "predict_proba"):
        raise TypeError("The saved model does not support probabilities. Re-run train_model.py.")

    model_name = type(model).__name__
    if INFO_PATH.exists():
        try:
            model_name = json.loads(INFO_PATH.read_text(encoding="utf-8")).get("best_model", model_name)
        except (json.JSONDecodeError, OSError):
            pass
    return model, vectorizer, model_name


def predict(text, model, vectorizer):
    """Clean the text, vectorize it, and return (predicted_class, {class: probability})."""
    cleaned = preprocess_text(text)
    if not cleaned:
        return None, None, cleaned
    features = vectorizer.transform([cleaned])
    probabilities = model.predict_proba(features)[0]
    prob_by_class = {str(c): float(p) for c, p in zip(model.classes_, probabilities)}
    predicted = max(prob_by_class, key=prob_by_class.get)
    return predicted, prob_by_class, cleaned


def set_example(text):
    st.session_state["news_text"] = text


# ---------------------------------------------------------------------------
# Load model (stop with a friendly message if it fails)
# ---------------------------------------------------------------------------
try:
    model, vectorizer, model_name = load_artifacts()
except Exception as e:  # file missing, version mismatch, corrupted file...
    st.title("📰 BBC News Article Classifier")
    st.error(f"Could not load the model.\n\n**Details:** {e}")
    st.info("Make sure `models/best_model.pkl` and `models/tfidf_vectorizer.pkl` exist, and that the "
            "scikit-learn version in `requirements.txt` matches the one used for training.")
    st.stop()

# ---------------------------------------------------------------------------
# Sidebar: About Project + supported categories
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("ℹ️ About Project")
    st.write(
        "This project classifies English news articles into **5 categories** using "
        "Natural Language Processing and Machine Learning."
    )
    st.markdown(
        f"""
**Pipeline**
1. Text cleaning (lowercase, remove URLs, punctuation, numbers)
2. Tokenization, stopword removal, lemmatization
3. TF-IDF vectorization
4. Classification model

**Selected model:** {model_name}

**Dataset:** [BBC News Classification (Kaggle)]({DATASET_LINK}) – 500 articles, 100 per class
"""
    )
    if RESULTS_PATH.exists():
        try:
            res = pd.read_csv(RESULTS_PATH)
            row = res[res["Model"] == model_name]
            if not row.empty:
                st.markdown("**Test-set performance (this model)**")
                st.metric("Accuracy", f"{row.iloc[0]['Accuracy']:.2%}")
                st.metric("Weighted F1-score", f"{row.iloc[0]['F1-score (weighted)']:.2%}")
        except Exception:
            pass  # performance box is optional

    st.header("📚 Supported Categories")
    for key in model.classes_:
        icon, label, desc = CATEGORY_INFO.get(str(key), ("📰", str(key).title(), ""))
        st.markdown(f"{icon} **{label}** – {desc}")

# ---------------------------------------------------------------------------
# Main page
# ---------------------------------------------------------------------------
st.title("📰 BBC News Article Classifier")
st.write("Paste or type a news article below and the model will predict its category.")

st.markdown("**Try an example:**")
cols = st.columns(len(EXAMPLES))
for col, (label, text) in zip(cols, EXAMPLES.items()):
    col.button(label, on_click=set_example, args=(text,), width="stretch")

user_text = st.text_area(
    "Enter news article text",
    key="news_text",
    height=220,
    placeholder="Paste a news article or headline here...",
)

predict_clicked = st.button("🔍 Predict Category", type="primary")

if predict_clicked:
    if not user_text or not user_text.strip():
        st.warning("Please enter some text before clicking Predict.")
    else:
        try:
            predicted, probs, cleaned = predict(user_text, model, vectorizer)
            if predicted is None:
                st.warning(
                    "After cleaning, no meaningful words were left (the text may contain only "
                    "numbers, symbols or very common words). Please enter a proper English news text."
                )
            else:
                n_words = len(user_text.split())
                if n_words < MIN_WORDS_WARNING:
                    st.info(f"Your text has only {n_words} words. Longer articles give more reliable predictions.")

                icon, label, desc = CATEGORY_INFO.get(predicted, ("📰", predicted.title(), ""))
                confidence = probs[predicted]

                st.subheader("Prediction Result")
                c1, c2 = st.columns(2)
                c1.metric("Predicted Category", f"{icon} {label}")
                c2.metric("Confidence", f"{confidence:.2%}")
                st.success(f"This article is classified as **{label}** – {desc}.")
                if confidence < 0.60:
                    st.warning("Confidence is low. The article may mix topics or be too short to be sure.")

                st.subheader("Probability Scores")
                prob_df = (
                    pd.DataFrame({"Category": list(probs.keys()), "Probability": list(probs.values())})
                    .sort_values("Probability", ascending=False)
                    .reset_index(drop=True)
                )
                st.bar_chart(prob_df.set_index("Category")["Probability"])
                table = prob_df.copy()
                table["Probability"] = table["Probability"].map(lambda p: f"{p:.2%}")
                st.dataframe(table, hide_index=True, width="stretch")

                with st.expander("See the cleaned text used by the model"):
                    st.write(cleaned)
        except Exception as e:
            st.error(f"Something went wrong while predicting: {e}")

st.markdown("---")
st.caption("NLP Semester Project • Multiclass Text Classification • Built with Python, scikit-learn and Streamlit")
