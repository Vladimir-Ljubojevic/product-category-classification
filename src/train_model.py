"""
Train a product category classifier (Linear SVM + TF-IDF) using product titles
and save the trained model to /models for later inference.
"""

import pandas as pd
import pickle
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "products.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "product_category_model.pkl"


def load_and_prepare_data(path: Path) -> pd.DataFrame:
    """
    Load dataset from CSV and prepare a clean dataframe with:
    - title (text input)
    - category (target label)
    """
    df = pd.read_csv(path)

    # Clean column names (remove leading/trailing spaces)
    df.columns = df.columns.str.strip()

    # Keep only relevant columns for supervised learning
    df = df[["Product Title", "Category Label"]].copy()

    # Drop rows with missing title/label
    df = df.dropna()

    # Rename columns for convenience
    df.columns = ["title", "category"]

    # Normalize category labels
    df["category"] = df["category"].astype(str).str.strip().str.lower()

    # Merge obvious duplicates (label noise reduction)
    df["category"] = df["category"].replace({
        "mobile phone": "mobile phones",
        "cpu": "cpus",
        "fridge": "fridges",
    })

    return df


def build_model() -> Pipeline:
    """
    Build ML pipeline:
    TF-IDF (word n-grams) -> Linear SVM classifier
    """
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=5000)),
        ("clf", LinearSVC()),
    ])


def main() -> None:
    print(f"Loading data from: {DATA_PATH}")
    df = load_and_prepare_data(DATA_PATH)

    print(f"Clean dataset shape: {df.shape}")
    print(f"Number of categories: {df['category'].nunique()}")

    X = df["title"]
    y = df["category"]

    # Stratified split keeps category proportions similar in train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = build_model()
    print("Training model...")
    model.fit(X_train, y_train)

    # Evaluate on test set
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print("\nEvaluation on test set")
    print("Accuracy:", acc)
    print("\nClassification report:\n")
    print(classification_report(y_test, y_pred))

    # Save trained model
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)

    print(f"\nModel saved to: {MODEL_PATH}")


if __name__ == "__main__":
    main()