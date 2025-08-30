import os
import sys
import joblib
import pandas as pd
import re
import string

MODEL_DIR = os.path.join("..", "models")
DEFAULT_MODEL = "LogisticRegression_model.joblib"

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

def detect_label_mapping(train_csv="../data/twitter_train.csv"):
    df = pd.read_csv(train_csv, header=None)
    df.columns = ["id", "topic", "label", "text"]
    unique_labels = sorted(df["label"].unique())

    if set(unique_labels) == {0, 4}:
        return {0: "Negative", 4: "Positive"}
    elif set(unique_labels) == {0, 1, 2}:
        return {0: "Negative", 1: "Neutral", 2: "Positive"}
    else:
        return {label: str(label) for label in unique_labels}

def predict_text(text, model_file=DEFAULT_MODEL):
    model_path = os.path.join(MODEL_DIR, model_file)
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file {model_file} not found in {MODEL_DIR}")

    label_map = detect_label_mapping()
    model = joblib.load(model_path)
    cleaned_text = clean_text(text)
    pred = model.predict([cleaned_text])[0]
    return label_map.get(pred, str(pred))
def predict_file(csv_path, model_file=DEFAULT_MODEL):
    model_path = os.path.join(MODEL_DIR, model_file)
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file {model_file} not found in {MODEL_DIR}")

    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Input CSV {csv_path} not found.")

    label_map = detect_label_mapping()
    model = joblib.load(model_path)

    df = pd.read_csv(csv_path, header=None)
    df.columns = ["id", "topic", "label", "text"]

    df["cleaned_text"] = df["text"].apply(clean_text)
    df["pred"] = model.predict(df["cleaned_text"])
    df["sentiment"] = df["pred"].map(label_map)

    output_path = "predictions.csv"
    df.to_csv(output_path, index=False)
    print(f"✅ Predictions saved to: {output_path}")
    return df

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("\nUsage:")
        print("  python predict.py \"Your tweet text here\" [ModelFileName]")
        print("  python predict.py ../data/twitter_val.csv [ModelFileName]")
        sys.exit(1)

    input_arg = sys.argv[1]
    model_file = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_MODEL

    if input_arg.endswith(".csv"):
        df = predict_file(input_arg, model_file)
        print(df[["text", "sentiment"]].head())
    else:
        sentiment = predict_text(input_arg, model_file)
        print(f"Predicted Sentiment ({model_file}): {sentiment}")
