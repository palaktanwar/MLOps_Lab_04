"""
main.py - FastAPI application to serve the Wine classification model.

This module exposes the trained Random Forest model as a REST API
with endpoints for health checks and predictions.
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from predict import load_model, predict
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Wine Classifier API",
    description="A REST API for classifying wine samples into one of three classes "
                "using a trained Random Forest model on the UCI Wine dataset.",
    version="1.0.0"
)

# Load model at startup
try:
    model = load_model()
except FileNotFoundError as e:
    logger.error(str(e))
    model = None


# ---- Pydantic Data Models ---- #

class WineFeatures(BaseModel):
    """
    Request body model representing the 13 features of the Wine dataset.
    """
    alcohol: float
    malic_acid: float
    ash: float
    alcalinity_of_ash: float
    magnesium: float
    total_phenols: float
    flavanoids: float
    nonflavanoid_phenols: float
    proanthocyanins: float
    color_intensity: float
    hue: float
    od280_od315_of_diluted_wines: float
    proline: float


class WinePredictionResponse(BaseModel):
    """
    Response model containing the predicted wine class.
    """
    predicted_class: int
    wine_class_name: str


# ---- API Endpoints ---- #

@app.get("/")
async def root():
    """
    Root endpoint that returns a welcome message.
    """
    return {"message": "Welcome to the Wine Classifier API. Visit /docs for documentation."}


@app.get("/health")
async def health_check():
    """
    Health check endpoint to verify the API and model are running.
    """
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded. Please train the model first by running train.py."
        )
    return {"status": "healthy", "model": "Random Forest Classifier", "dataset": "Wine"}


@app.post("/predict", response_model=WinePredictionResponse)
async def predict_wine(wine_data: WineFeatures):
    """
    Predict the wine class given 13 input features.

    Args:
        wine_data (WineFeatures): The input features for prediction.

    Returns:
        WinePredictionResponse: The predicted class and class name.
    """
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded. Please train the model first by running train.py."
        )

    try:
        features = [
            wine_data.alcohol,
            wine_data.malic_acid,
            wine_data.ash,
            wine_data.alcalinity_of_ash,
            wine_data.magnesium,
            wine_data.total_phenols,
            wine_data.flavanoids,
            wine_data.nonflavanoid_phenols,
            wine_data.proanthocyanins,
            wine_data.color_intensity,
            wine_data.hue,
            wine_data.od280_od315_of_diluted_wines,
            wine_data.proline
        ]

        prediction = predict(model, features)

        class_names = {0: "Class_0", 1: "Class_1", 2: "Class_2"}

        return WinePredictionResponse(
            predicted_class=prediction,
            wine_class_name=class_names.get(prediction, "Unknown")
        )

    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")