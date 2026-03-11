"""
predict.py - Load the trained model and make predictions.

This module provides functionality to load the saved Random Forest model
and predict the wine class given input features.
"""

import os
import joblib
import numpy as np
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Path to the saved model
MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "model", "wine_model.pkl")


def load_model():
    """
    Load the trained model from disk.

    Returns:
        model: The loaded RandomForestClassifier.

    Raises:
        FileNotFoundError: If the model file does not exist.
    """
    if not os.path.exists(MODEL_PATH):
        logger.error(f"Model file not found at {MODEL_PATH}")
        raise FileNotFoundError(
            f"Model file not found at {MODEL_PATH}. Please run train.py first."
        )
    model = joblib.load(MODEL_PATH)
    logger.info("Model loaded successfully.")
    return model


def predict(model, features: list) -> int:
    """
    Make a prediction using the trained model.

    Args:
        model: The trained RandomForestClassifier.
        features (list): A list of 13 feature values for the Wine dataset.

    Returns:
        int: The predicted wine class (0, 1, or 2).
    """
    input_array = np.array(features).reshape(1, -1)
    prediction = model.predict(input_array)
    return int(prediction[0])


if __name__ == "__main__":
    # Quick test with sample data
    model = load_model()
    sample_features = [
        13.0, 1.5, 2.3, 15.0, 100.0, 2.8, 3.0,
        0.28, 2.3, 5.6, 1.0, 3.2, 1050.0
    ]
    result = predict(model, sample_features)
    print(f"Predicted wine class: {result}")