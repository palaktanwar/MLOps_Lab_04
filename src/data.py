"""
data.py - Data loading and preparation for the Wine classification model.

This module handles loading the Wine dataset from sklearn and splitting
it into training and testing sets.
"""

from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
import pandas as pd
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_data():
    """
    Load the Wine dataset from sklearn and return it as a pandas DataFrame
    along with the target labels.

    Returns:
        X (pd.DataFrame): Feature matrix with column names.
        y (pd.Series): Target labels (wine class 0, 1, or 2).
    """
    logger.info("Loading Wine dataset...")
    wine = load_wine()
    X = pd.DataFrame(wine.data, columns=wine.feature_names)
    y = pd.Series(wine.target, name="target")
    logger.info(f"Dataset loaded: {X.shape[0]} samples, {X.shape[1]} features")
    return X, y


def split_data(X, y, test_size=0.2, random_state=42):
    """
    Split the data into training and testing sets.

    Args:
        X (pd.DataFrame): Feature matrix.
        y (pd.Series): Target labels.
        test_size (float): Proportion of the dataset to include in the test split.
        random_state (int): Random seed for reproducibility.

    Returns:
        Tuple of (X_train, X_test, y_train, y_test).
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    logger.info(f"Train set: {X_train.shape[0]} samples | Test set: {X_test.shape[0]} samples")
    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)
    print(f"\nFeature columns: {list(X.columns)}")
    print(f"Target classes: {list(set(y))}")