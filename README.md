# 📰 BBC News Article Classification Using NLP and Machine Learning

A multiclass text classification project that predicts the category of an English news article
(**Business, Entertainment, Politics, Sport, Tech**) and serves the model through a Streamlit web app.

| Item | Link |
|---|---|
| Dataset source | https://www.kaggle.com/datasets/yufengdev/bbc-text-categorization |
| GitHub repository | https://github.com/Maheen-Asif/BBC-NEWS-CLASSIFIER |
| Live deployed app | https://bbc-news-classifier-6aubjwjljhqhxa8xqyrhmu.streamlit.app/ |

## Dataset
- File: `dataset/bbc_text_500_samples.csv` (500 articles, English)
- Input column: `text` | Target column: `category`
- 5 classes, 100 articles each (balanced); no missing values and no duplicates were found.
- The dataset was used as provided; labels were not changed.

## Method
1. **Preprocessing** (`preprocessing.py`): lowercase, HTML/URL removal, punctuation/special character/number removal, tokenization, stopword removal, lemmatization. The original text is kept; cleaned text goes in a new `clean_text` column.
2. **Split:** 80% train / 20% test, `random_state=42`, stratified.
3. **TF-IDF** (fitted on training data only): `max_features=5000`, `ngram_range=(1, 2)`, `min_df=2`, `max_df=0.95`, `sublinear_tf=True`.
4. **Models:** Multinomial Naive Bayes, Logistic Regression, SVM (LinearSVC).
5. **Evaluation:** accuracy, weighted precision, recall, F1-score, classification report, confusion matrix.
6. **Best model** is chosen automatically by the highest weighted F1-score on the test set and saved with Joblib together with the TF-IDF vectorizer.

## Results (test set, 100 articles)
| Model | Accuracy | Precision (weighted) | Recall (weighted) | F1 (weighted) |
|---|---|---|---|---|
| Multinomial Naive Bayes | 0.9800 | 0.9805 | 0.9800 | 0.9800 |
| Logistic Regression | 0.9800 | 0.9810 | 0.9800 | 0.9797 |
| SVM (LinearSVC) | 0.9800 | 0.9810 | 0.9800 | 0.9797 |

**Selected model:** Multinomial Naive Bayes. The three models perform almost identically (each classified 98 of 100 test articles correctly); Naive Bayes is selected because it has the highest weighted F1-score and it provides real probability scores for the app.
The numbers above are written to `evaluation_results.csv` by `train_model.py`. Confusion matrices and other charts are in `visualizations/`.

## Project structure
```
BBC_News_Classifier/
├── dataset/
│   └── bbc_text_500_samples.csv
├── models/
│   ├── best_model.pkl
│   ├── tfidf_vectorizer.pkl
│   └── model_info.json
├── visualizations/            # confusion matrices, class distribution, model comparison
├── app.py                     # Streamlit web application
├── preprocessing.py           # preprocessing shared by training and the app
├── train_model.py             # trains, evaluates and saves the model
├── requirements.txt
├── README.md
├── evaluation_results.csv
├── classification_reports.txt
└── .gitignore
```

## Setup and run locally
```bash
git clone <your-repository-url>
cd BBC_News_Classifier
python -m venv venv
venv\Scripts\activate          # Windows   (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt

python train_model.py          # optional: retrains and re-creates the files in models/
streamlit run app.py           # starts the web app at http://localhost:8501
```
The app loads the saved model and vectorizer; it does **not** retrain when it starts.

> **Important:** `requirements.txt` pins `scikit-learn==1.9.1`, the version that created the `.pkl` files.
> Saved scikit-learn models can fail to load with a different version. If you retrain in another
> environment (for example Google Colab), put that environment's `scikit-learn` version
> (`import sklearn; print(sklearn.__version__)`) in `requirements.txt`.

## Web application features
- Text box and **Predict** button; example articles for quick testing
- Predicted category, confidence and probability scores for all 5 classes (chart and table)
- Handles empty input, text with no meaningful words, and missing model files with clear messages
- About Project section and the list of supported categories

## Deploy on Streamlit Community Cloud
1. Push this folder to a public GitHub repository (the `models/` and `dataset/` folders must be included).
2. Go to https://share.streamlit.io and sign in with GitHub.
3. Click **Create app**, choose the repository and branch, set the main file to `app.py`, and click **Deploy**.
4. Open the generated link, test all five categories, and paste the link in the table at the top of this README.

## Technologies
Python, Pandas, NumPy, Matplotlib, Seaborn, NLTK, Scikit-learn, Joblib, Streamlit
