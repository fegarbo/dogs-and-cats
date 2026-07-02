from fastapi import FastAPI, File, UploadFile
import tensorflow as tf
from PIL import Image
import numpy as np

api = FastAPI(docs_url="/", title="API Cats vs. Dogs - LLM Master")

# Carregar modelo
MODEL_PATH = "model_transfer.keras"
IMG_SIZE = 224
model = tf.keras.models.load_model(MODEL_PATH)

@api.get("/check")
async def check():
    return {"check": "It's working"}

@api.post("/predict")
async def predict(file: UploadFile = File(...)):
    # Read image
    image = Image.open(file.file).convert("RGB")

    # Preprocess
    x = tf.convert_to_tensor(image, dtype=tf.float32)
    x = tf.image.resize(x, (IMG_SIZE, IMG_SIZE))
    x = tf.keras.applications.resnet50.preprocess_input(x)
    x = tf.expand_dims(x, axis=0)

    # Inference
    y = model.predict(x, verbose=0)

    # Postprocess
    prob = float(y[0][0])
    pred = 1 if prob >= 0.5 else 0
    label = "dog" if pred == 1 else "cat"

    # Return results
    return {"label": label, "prob": prob}