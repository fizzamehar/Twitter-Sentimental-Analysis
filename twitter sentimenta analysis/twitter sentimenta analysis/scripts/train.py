import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import re
import string
import joblib
from sklearn.model_selection import GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    classification_report,
    accuracy_score,
    confusion_matrix,
    f1_score
)

DATA_PATH = os.path.join("..", "data")
TRAIN_FILE = os.path.join(DATA_PATH, "twitter_train.csv")  # ✅ Your file name
VAL_FILE = os.path.join(DATA_PATH, "twitter_val.csv")      # ✅ Your file name
MODEL_DIR = os.path.join("..", "models")
ARTIFACTS_DIR = os.path.join("..", "artifacts")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(ARTIFACTS_DIR, exist_ok=True)

URL_RE = re.compile(r"http\S+|www\.\S+")
MENT_RE = re.compile(r"@\w+")
HASH_RE = re.compile(r"#")
NUM_RE = re.compile(r"\d+")
MULTISPACE_RE = re.compile(r"\s+")
PUNCT_TABLE = str.maketrans("", "", string.punctuation)

def clean_text(text):
    text = str(text)
    text = URL_RE.sub(" ", text)
    text = MENT_RE.sub(" ", text)
    text = HASH_RE.sub("", text)
    text = NUM_RE.sub(" ", text)
    text = text.translate(PUNCT_TABLE)
    text = text.lower()
    text = MULTISPACE_RE.sub(" ", text).strip()
    return text

def load_data(path):
    df = pd.read_csv(path, header=None)
    if df.shape[1] < 4:
        raise ValueError(f"Expected at least 4 columns, got {df.shape[1]}")
    df.columns = ["id", "topic", "label", "text"]
    df = df.dropna(subset=["text", "label"])
    return df["text"].astype(str).tolist(), df["label"].tolist(), df

def plot_class_distribution(df):
    plt.figure(figsize=(6, 4))
    sns.countplot(x="label", data=df, palette="viridis")
    plt.title("Class Distribution")
    plt.xlabel("Sentiment Label")
    plt.ylabel("Count")
    save_path = os.path.join(ARTIFACTS_DIR, "class_distribution.png")
    plt.savefig(save_path)
    plt.close()
    print(f"Class distribution plot saved at: {save_path}")

def train_and_evaluate(X_train, y_train, X_val, y_val):
    models = {
        "LogisticRegression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "NaiveBayes": MultinomialNB()
    }

    performance = []

    for name, clf in models.items():
        pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(
                max_features=20000,
                ngram_range=(1, 2),
                preprocessor=clean_text
            )),
            ("clf", clf)
        ])

        if name == "LogisticRegression":
            param_grid = {"clf__C": [0.1, 1.0, 5.0]}
        else:
            param_grid = {"clf__alpha": [0.1, 1.0, 5.0]}

        print(f"\n=== Training {name} with GridSearch ===")
        gs = GridSearchCV(pipeline, param_grid, cv=3, n_jobs=-1, verbose=1)
        gs.fit(X_train, y_train)

        preds = gs.predict(X_val)
        acc = accuracy_score(y_val, preds)
        f1 = f1_score(y_val, preds, average="weighted")

        print("Best parameters:", gs.best_params_)
        print(f"Validation Accuracy ({name}): {acc:.4f}")
        print(f"Weighted F1-Score ({name}): {f1:.4f}")
        print("Classification Report:\n", classification_report(y_val, preds))

        performance.append({"Model": name, "Accuracy": acc, "F1-Score": f1})

        model_path = os.path.join(MODEL_DIR, f"{name}_model.joblib")
        joblib.dump(gs.best_estimator_, model_path)
        print(f"Saved {name} model at: {model_path}")

    df_perf = pd.DataFrame(performance)
    plt.figure(figsize=(6, 4))
    df_perf.set_index("Model")[["Accuracy", "F1-Score"]].plot(kind="bar", figsize=(7, 5))
    plt.title("Model Performance Comparison")
    plt.ylabel("Score")
    plt.tight_layout()
    save_path = os.path.join(ARTIFACTS_DIR, "model_performance.png")
    plt.savefig(save_path)
    plt.close()
    print(f"Model performance comparison saved at: {save_path}")

def main():
    print("Loading dataset...")
    X_train, y_train, train_df = load_data(TRAIN_FILE)
    X_val, y_val, _ = load_data(VAL_FILE)

    print("\nPerforming EDA...")
    plot_class_distribution(train_df)

    print("\nTraining models...")
    train_and_evaluate(X_train, y_train, X_val, y_val)

if __name__ == "__main__":
    main()
