import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.metrics import (
    classification_report,
    accuracy_score,
    confusion_matrix,
    roc_curve,
    auc,
    f1_score
)
import numpy as np
import re
import string

DATA_PATH = os.path.join("..", "data")
VAL_FILE = os.path.join(DATA_PATH, "twitter_val.csv")  
MODEL_DIR = os.path.join("..", "models")
ARTIFACTS_DIR = os.path.join("..", "artifacts")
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
    return df["text"].astype(str).tolist(), df["label"].astype(str).tolist()

def plot_confusion_matrix(y_true, y_pred, model_name):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title(f"Confusion Matrix - {model_name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    save_path = os.path.join(ARTIFACTS_DIR, f"{model_name}_confusion_matrix.png")
    plt.savefig(save_path)
    plt.close()
    print(f"Confusion matrix saved at: {save_path}")

def plot_roc_curve(y_true, y_score, model_name):
    try:
        y_true = np.array(y_true).astype(int)
        y_score = np.array(y_score)
        fpr, tpr, _ = roc_curve(y_true, y_score, pos_label=2)
        roc_auc = auc(fpr, tpr)

        plt.figure(figsize=(6, 4))
        plt.plot(fpr, tpr, color="blue", label=f"AUC = {roc_auc:.2f}")
        plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
        plt.title(f"ROC Curve - {model_name}")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.legend()
        save_path = os.path.join(ARTIFACTS_DIR, f"{model_name}_roc_curve.png")
        plt.savefig(save_path)
        plt.close()
        print(f"ROC curve saved at: {save_path}")
    except Exception as e:
        print(f"Skipping ROC curve for {model_name} (Error: {e})")

def evaluate_model(model_path, X_val, y_val):
    model_name = os.path.basename(model_path).replace(".joblib", "")
    print(f"\n=== Evaluating {model_name} ===")

    model = joblib.load(model_path)
    preds = model.predict(X_val)

    acc = accuracy_score(y_val, preds)
    f1 = f1_score(y_val, preds, average="weighted")
    print(f"Accuracy: {acc:.4f}")
    print(f"Weighted F1-Score: {f1:.4f}")
    print("Classification Report:\n", classification_report(y_val, preds))

    plot_confusion_matrix(y_val, preds, model_name)

    try:
        if hasattr(model, "predict_proba"):
            y_scores = model.predict_proba(X_val)
            if y_scores.shape[1] == 2:
                y_scores = y_scores[:, 1]
            else:
                y_scores = np.max(y_scores, axis=1)
            plot_roc_curve(y_val, y_scores, model_name)
    except Exception:
        pass

    return {"Model": model_name, "Accuracy": acc, "F1-Score": f1}

def main():
    X_val, y_val = load_data(VAL_FILE)
    X_val = [clean_text(t) for t in X_val]

    results = []
    model_files = ["LogisticRegression_model.joblib", "NaiveBayes_model.joblib"]

    for model_file in model_files:
        model_path = os.path.join(MODEL_DIR, model_file)
        if os.path.exists(model_path):
            results.append(evaluate_model(model_path, X_val, y_val))
        else:
            print(f"Model {model_file} not found, skipping.")

    df_results = pd.DataFrame(results)
    df_results.to_csv(os.path.join(ARTIFACTS_DIR, "model_evaluation_summary.csv"), index=False)

    plt.figure(figsize=(6, 4))
    df_results.set_index("Model")[["Accuracy", "F1-Score"]].plot(kind="bar", figsize=(7, 5))
    plt.title("Model Performance Comparison")
    plt.ylabel("Score")
    plt.tight_layout()
    save_path = os.path.join(ARTIFACTS_DIR, "model_performance_comparison.png")
    plt.savefig(save_path)
    plt.close()
    print(f"\nModel evaluation summary saved at: {save_path}")

if __name__ == "__main__":
    main()
