"""
train.py - Train a Random Forest Classifier on the Wine dataset.

This module trains the model, evaluates it on the test set,
and saves the trained model as a pickle file.
"""

import os
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from data import load_data, split_data
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Path to save the trained model
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "model")
MODEL_PATH = os.path.join(MODEL_DIR, "wine_model.pkl")


def train_model():
    """
    Train a Random Forest Classifier on the Wine dataset,
    evaluate its performance, and save the model to disk.

    Returns:
        model: The trained RandomForestClassifier.
    """
    # Load and split data
    X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)

    # Initialize and train the Random Forest Classifier
    logger.info("Training Random Forest Classifier...")
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        random_state=42
    )
    model.fit(X_train, y_train)
    logger.info("Model training complete.")

    # Evaluate model
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    logger.info(f"Test Accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["Class_0", "Class_1", "Class_2"]))

    # Save the trained model
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    logger.info(f"Model saved to {MODEL_PATH}")

    return model


if __name__ == "__main__":
    train_model()