
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import tensorflow as tf
import numpy as np
from fastapi.middleware.cors import CORSMiddleware


# Initialize FastAPI
app = FastAPI(title="DigitLab API")


# Configure CORS for local development and Vercel
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5501",
        "http://localhost:5501",
        "https://hand-written-digit-classifier-git-main-turjo4620s-projects.vercel.app"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)


# Load the trained model once when the application starts
model = tf.keras.models.load_model("digitlab_mnist.keras")


# Define prediction request schema
class PredictionRequest(BaseModel):
    pixels: list[float]


# API health-check endpoint
@app.get("/")
def home():
    return {
        "message": "DigitLab API is running!"
    }


# Digit prediction endpoint
@app.post("/predict")
def predict(request: PredictionRequest):

    # Validate input size
    if len(request.pixels) != 784:
        raise HTTPException(
            status_code=400,
            detail="Expected exactly 784 pixel values."
        )

    # Convert input into a NumPy array
    image = np.array(
        request.pixels,
        dtype=np.float32
    )

    # Reshape input for model prediction
    image = image.reshape(1, 784)

    # Generate class probabilities
    probabilities = model.predict(
        image,
        verbose=0
    )[0]

    # Find the predicted digit
    predicted_digit = int(np.argmax(probabilities))

    # Return prediction results
    return {
        "predicted_digit": predicted_digit,
        "confidence": float(probabilities[predicted_digit]),
        "probabilities": [
            float(p) for p in probabilities
        ]
    }
