from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import tensorflow as tf
import numpy as np
from fastapi.middleware.cors import CORSMiddleware


app = FastAPI(title="DigitLab API")

app.add_middleware(
    CORSMiddleware,
allow_origins=[
    "http://127.0.0.1:5501",
    "http://localhost:5501"
],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

# Load the trained model once
model = tf.keras.models.load_model("digitlab_mnist.keras")


class PredictionRequest(BaseModel):
    pixels: list[float]


@app.get("/")
def home():
    return {"message": "DigitLab API is running!"}


@app.post("/predict")
def predict(request: PredictionRequest):

    if len(request.pixels) != 784:
        raise HTTPException(
            status_code=400,
            detail="Expected exactly 784 pixel values."
        )

    image = np.array(request.pixels, dtype=np.float32)
    image = image.reshape(1, 784)

    probabilities = model.predict(image, verbose=0)[0]

    predicted_digit = int(np.argmax(probabilities))

    return {
        "predicted_digit": predicted_digit,
        "confidence": float(probabilities[predicted_digit]),
        "probabilities": [
            float(p) for p in probabilities
        ]
    }