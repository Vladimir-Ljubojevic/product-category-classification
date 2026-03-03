"""
Interactive CLI tool for predicting product category
based on product title using a trained ML model.
"""

import pickle
from pathlib import Path


# Define project root and model path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "product_category_model.pkl"


def main() -> None:
    """
    Load trained model and start interactive prediction loop.
    """

    # Check if model file exists
    if not MODEL_PATH.exists():
        print(f"Model file not found: {MODEL_PATH}")
        print("Run: python src/train_model.py")
        return

    # Load trained model
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)

    print("✅ Product Category Predictor")
    print("Type a product title and press Enter.")
    print("Type 'exit' to quit.\n")

    # Interactive prediction loop
    while True:
        title = input("Enter product title: ").strip()

        # Exit condition
        if title.lower() in {"exit", "quit"}:
            print("Bye!")
            break

        # Normalize input for rule-based checks
        title_l = title.lower()

        # Business rules for specific model-code patterns
        # Some product codes (e.g. SBS, KGV) are strongly associated with fridge freezers
        if "sbs" in title_l or "kgv" in title_l:
            pred = "fridge freezers"
        else:
            # Default to ML model prediction
            pred = model.predict([title])[0]

        print("Predicted category:", pred, "\n")


if __name__ == "__main__":
    main()