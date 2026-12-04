"""
BBC News Article Classification - Training Script
=================================================
Steps performed:
  1. Dataset exploration (shape, head/tail, info, missing, duplicates, classes)
  2. Text cleaning and preprocessing (creates a separate `clean_text` column)
  3. TF-IDF vectorization (fitted on training data ONLY)
  4. Stratified 80/20 train-test split (random_state=42)
  5. Training: Multinomial Naive Bayes, Logistic Regression, LinearSVC
  6. Evaluation: accuracy, precision, recall, F1 (weighted), report, confusion matrix
  7. Best model selection (by weighted F1 on the test set) and saving with Joblib

Run from the project folder:
    python train_model.py

The function `preprocess_text()` (in preprocessing.py) is reused by the Streamlit app so that
training and prediction use EXACTLY the same preprocessing.
"""

import json
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # no display needed; figures are saved to files
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import CalibratedClassifierCV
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

# --------------------------------------------------------------------------
# Paths (relative to this file, so the project works on any computer)
# --------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "dataset" / "bbc_text_500_samples.csv"
MODELS_DIR = BASE_DIR / "models"
VIS_DIR = BASE_DIR / "visualizations"
MODEL_PATH = MODELS_DIR / "best_model.pkl"
VECTORIZER_PATH = MODELS_DIR / "tfidf_vectorizer.pkl"
RESULTS_CSV = BASE_DIR / "evaluation_results.csv"
REPORTS_TXT = BASE_DIR / "classification_reports.txt"
METADATA_JSON = MODELS_DIR / "model_info.json"

TEXT_COL = "text"          # input column
TARGET_COL = "category"    # target column
CLEAN_COL = "clean_text"   # new column created by preprocessing
RANDOM_STATE = 42


# --------------------------------------------------------------------------
# Preprocessing (shared with app.py - see preprocessing.py)
# --------------------------------------------------------------------------
from preprocessing import preprocess_text  # noqa: E402


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def section(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def evaluate_model(name, model, X_test, y_test, labels):
    """Return a dict of metrics, the report text and the confusion matrix."""
    y_pred = model.predict(X_test)
    metrics = {
        "Model": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision (weighted)": precision_score(y_test, y_pred, average="weighted", zero_division=0),
        "Recall (weighted)": recall_score(y_test, y_pred, average="weighted", zero_division=0),
        "F1-score (weighted)": f1_score(y_test, y_pred, average="weighted", zero_division=0),
    }
    report = classification_report(y_test, y_pred, labels=labels, zero_division=0)
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    return metrics, report, cm


def save_confusion_matrix(cm, labels, name, path):
    plt.figure(figsize=(7, 5.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.title(f"Confusion Matrix - {name}")
    plt.xlabel("Predicted Class")
    plt.ylabel("Actual Class")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


# --------------------------------------------------------------------------
# Main pipeline
# --------------------------------------------------------------------------
def main():
    MODELS_DIR.mkdir(exist_ok=True)
    VIS_DIR.mkdir(exist_ok=True)

    # ---------------- STEP 1: DATASET EXPLORATION ----------------
    section("STEP 1: DATASET EXPLORATION")
    if not DATA_PATH.exists():
        sys.exit(f"ERROR: Dataset not found at {DATA_PATH}\n"
                 f"Place 'bbc_text_500_samples.csv' inside the 'dataset' folder.")

    df = pd.read_csv(DATA_PATH)
    for col in (TEXT_COL, TARGET_COL):
        if col not in df.columns:
            sys.exit(f"ERROR: Column '{col}' not found. Columns present: {list(df.columns)}")

    print(f"Input column  : '{TEXT_COL}'")
    print(f"Target column : '{TARGET_COL}'")
    print(f"\nDataset shape: {df.shape}")
    print(f"Column names : {list(df.columns)}")
    print("\nFirst 5 records:")
    print(df.head().to_string(max_colwidth=80))
    print("\nLast 5 records:")
    print(df.tail().to_string(max_colwidth=80))
    print("\nDataset info:")
    df.info()
    print("\nData types:")
    print(df.dtypes)

    missing = df.isnull().sum()
    n_dup_rows = int(df.duplicated().sum())
    n_dup_text = int(df[TEXT_COL].duplicated().sum())
    print("\nMissing values per column:")
    print(missing)
    print(f"\nDuplicate rows (entire record) : {n_dup_rows}")
    print(f"Duplicate texts (text column)  : {n_dup_text}")
    print(f"Number of unique classes       : {df[TARGET_COL].nunique()}")
    print("\nClass distribution:")
    print(df[TARGET_COL].value_counts())

    # Handle missing values / duplicates transparently (nothing is changed silently)
    before = len(df)
    df = df.dropna(subset=[TEXT_COL, TARGET_COL])
    df = df.drop_duplicates(subset=[TEXT_COL]).reset_index(drop=True)
    print(f"\nRows removed for missing values/duplicates: {before - len(df)} "
          f"(dataset still has {len(df)} rows)")

    # Visualization: class distribution
    plt.figure(figsize=(7, 4.5))
    order = sorted(df[TARGET_COL].unique())
    ax = sns.countplot(data=df, x=TARGET_COL, order=order, hue=TARGET_COL, palette="viridis", legend=False)
    for container in ax.containers:
        ax.bar_label(container)
    plt.title("Class Distribution of BBC News Dataset")
    plt.xlabel("Category")
    plt.ylabel("Number of Articles")
    plt.tight_layout()
    plt.savefig(VIS_DIR / "class_distribution.png", dpi=150)
    plt.close()

    # ---------------- STEP 2: TEXT PREPROCESSING ----------------
    section("STEP 2: TEXT CLEANING AND PREPROCESSING")
    df[CLEAN_COL] = df[TEXT_COL].apply(preprocess_text)  # original `text` is preserved

    empty_after = int((df[CLEAN_COL].str.strip() == "").sum())
    print(f"Articles that became empty after cleaning: {empty_after}")
    if empty_after:
        df = df[df[CLEAN_COL].str.strip() != ""].reset_index(drop=True)
        print(f"Removed them. Remaining rows: {len(df)}")

    sample = df.iloc[0]
    print("\nExample (before vs after cleaning):")
    print("ORIGINAL :", sample[TEXT_COL][:300], "...")
    print("CLEANED  :", sample[CLEAN_COL][:300], "...")

    df["original_word_count"] = df[TEXT_COL].str.split().str.len()
    df["clean_word_count"] = df[CLEAN_COL].str.split().str.len()
    print(f"\nAverage words per article: before = {df['original_word_count'].mean():.1f}, "
          f"after = {df['clean_word_count'].mean():.1f}")

    plt.figure(figsize=(7, 4.5))
    sns.boxplot(data=df, x=TARGET_COL, y="clean_word_count", order=order,
                hue=TARGET_COL, palette="viridis", legend=False)
    plt.title("Cleaned Article Length (words) by Category")
    plt.xlabel("Category")
    plt.ylabel("Words after preprocessing")
    plt.tight_layout()
    plt.savefig(VIS_DIR / "text_length_by_category.png", dpi=150)
    plt.close()

    # ---------------- STEP 4: TRAIN-TEST SPLIT ----------------
    # (split BEFORE vectorizing so the vectorizer never sees test data)
    section("STEP 4: TRAIN-TEST SPLIT (80% / 20%, stratified)")
    X = df[CLEAN_COL]
    y = df[TARGET_COL]
    X_train_text, X_test_text, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )
    print(f"Training samples: {len(X_train_text)}")
    print(f"Testing samples : {len(X_test_text)}")
    print("\nTraining class counts:")
    print(y_train.value_counts())
    print("\nTesting class counts:")
    print(y_test.value_counts())
    assert set(y_train.unique()) == set(y_test.unique()) == set(y.unique()), \
        "All classes must appear in both train and test sets"

    # ---------------- STEP 3: TF-IDF ----------------
    section("STEP 3: TF-IDF VECTORIZATION (fit on training data only)")
    vectorizer = TfidfVectorizer(
        max_features=5000,   # keep the 5000 most useful terms
        ngram_range=(1, 2),  # single words and two-word phrases
        min_df=2,            # ignore terms that appear in fewer than 2 articles
        max_df=0.95,         # ignore terms that appear in more than 95% of articles
        sublinear_tf=True,   # use 1 + log(tf) to dampen very frequent words
    )
    X_train = vectorizer.fit_transform(X_train_text)  # fit ONLY on training data
    X_test = vectorizer.transform(X_test_text)        # test data is only transformed
    print(f"TF-IDF parameters: {vectorizer.get_params()['max_features']} max features, "
          f"ngram_range={vectorizer.ngram_range}, min_df={vectorizer.min_df}, "
          f"max_df={vectorizer.max_df}, sublinear_tf={vectorizer.sublinear_tf}")
    print(f"Training matrix shape: {X_train.shape}")
    print(f"Testing matrix shape : {X_test.shape}")

    # ---------------- STEP 5: MODEL TRAINING ----------------
    section("STEP 5: MODEL TRAINING")
    models = {
        "Multinomial Naive Bayes": MultinomialNB(alpha=0.1),
        "Logistic Regression": LogisticRegression(max_iter=1000, C=10, random_state=RANDOM_STATE),
        "SVM (LinearSVC)": LinearSVC(C=1.0, random_state=RANDOM_STATE),
    }
    for name, model in models.items():
        model.fit(X_train, y_train)
        print(f"Trained: {name}")

    # ---------------- STEP 6: MODEL EVALUATION ----------------
    section("STEP 6: MODEL EVALUATION")
    labels = sorted(y.unique())
    results, reports, fitted = [], {}, dict(models)

    for name, model in models.items():
        metrics, report, cm = evaluate_model(name, model, X_test, y_test, labels)
        results.append(metrics)
        reports[name] = report
        print(f"\n--- {name} ---")
        print(f"Accuracy: {metrics['Accuracy']:.4f} | Precision: {metrics['Precision (weighted)']:.4f} | "
              f"Recall: {metrics['Recall (weighted)']:.4f} | F1: {metrics['F1-score (weighted)']:.4f}")
        print(report)
        print("Confusion matrix (rows = actual, columns = predicted):")
        print(pd.DataFrame(cm, index=labels, columns=labels))
        safe = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
        save_confusion_matrix(cm, labels, name, VIS_DIR / f"confusion_matrix_{safe}.png")

    # Best model = highest weighted F1 on the actual test set
    results_df = pd.DataFrame(results)
    best_name = results_df.loc[results_df["F1-score (weighted)"].idxmax(), "Model"]
    best_model = fitted[best_name]

    # The app needs probabilities. LinearSVC only gives decision scores, so if it
    # wins we calibrate it (on training data only) and evaluate the calibrated version.
    if not hasattr(best_model, "predict_proba"):
        print(f"\n'{best_name}' has no predict_proba. Calibrating it with "
              f"CalibratedClassifierCV (5-fold, training data only) to get real probabilities...")
        calibrated = CalibratedClassifierCV(best_model, cv=5, method="sigmoid")
        calibrated.fit(X_train, y_train)
        cal_name = f"{best_name} + Probability Calibration"
        metrics, report, cm = evaluate_model(cal_name, calibrated, X_test, y_test, labels)
        results.append(metrics)
        reports[cal_name] = report
        print(f"{cal_name}: Accuracy {metrics['Accuracy']:.4f} | F1 {metrics['F1-score (weighted)']:.4f}")
        print(report)
        save_confusion_matrix(cm, labels, cal_name, VIS_DIR / "confusion_matrix_calibrated_svm.png")
        results_df = pd.DataFrame(results)
        best_name, best_model = cal_name, calibrated

    # ---------------- Comparison table ----------------
    section("MODEL COMPARISON TABLE")
    results_df = results_df.round(4)
    print(results_df.to_string(index=False))
    results_df.to_csv(RESULTS_CSV, index=False)

    with open(REPORTS_TXT, "w", encoding="utf-8") as f:
        for name, rep in reports.items():
            f.write(f"=== {name} ===\n{rep}\n\n")

    plot_df = results_df.melt(id_vars="Model", var_name="Metric", value_name="Score")
    plt.figure(figsize=(10, 5.5))
    ax = sns.barplot(data=plot_df, x="Metric", y="Score", hue="Model")
    ax.set_ylim(0.8, 1.02)
    plt.title("Model Comparison on the Test Set")
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(VIS_DIR / "model_comparison.png", dpi=150)
    plt.close()

    # Save the selected model and the fitted vectorizer with Joblib
    section("STEP 7: BEST MODEL SELECTION AND SAVING")
    best_row = results_df[results_df["Model"] == best_name].iloc[0]
    print(f"Best model (by weighted F1 on test set): {best_name}")
    print(f"  Accuracy = {best_row['Accuracy']:.4f}, Weighted F1 = {best_row['F1-score (weighted)']:.4f}")

    joblib.dump(best_model, MODEL_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)
    with open(METADATA_JSON, "w", encoding="utf-8") as f:
        json.dump({"best_model": best_name, "classes": [str(c) for c in best_model.classes_]}, f, indent=2)
    print(f"Saved model      -> {MODEL_PATH}")
    print(f"Saved vectorizer -> {VECTORIZER_PATH}")

    # ---------------- Reload test: proves reuse without retraining ----------------
    loaded_model = joblib.load(MODEL_PATH)
    loaded_vec = joblib.load(VECTORIZER_PATH)
    X_check = loaded_vec.transform(X_test_text)
    same = np.array_equal(loaded_model.predict(X_check), best_model.predict(X_test))
    print(f"\nReload check: loaded model gives identical predictions -> {same}")
    assert same, "Saved model/vectorizer do not reproduce the predictions!"

    demo = "The football team won the championship after a late goal in the final match."
    demo_vec = loaded_vec.transform([preprocess_text(demo)])
    pred = loaded_model.predict(demo_vec)[0]
    proba = loaded_model.predict_proba(demo_vec)[0]
    print(f"Demo prediction: '{demo}'\n  -> {pred} (confidence {proba.max():.2%})")

    print("\nDONE. Files created:")
    for p in [MODEL_PATH, VECTORIZER_PATH, METADATA_JSON, RESULTS_CSV, REPORTS_TXT]:
        print("  ", p.relative_to(BASE_DIR))
    for p in sorted(VIS_DIR.glob("*.png")):
        print("  ", p.relative_to(BASE_DIR))


if __name__ == "__main__":
    main()
