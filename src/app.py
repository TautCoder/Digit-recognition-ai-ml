import streamlit as st
import numpy as np
from PIL import Image, ImageOps
import tensorflow as tf
import os

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "mnist_cnn.h5")

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

def preprocess_image(img):
    img = img.convert("L")
    img = ImageOps.invert(img)
    img = img.resize((28,28))
    arr = np.array(img).astype("float32") / 255.0
    arr = arr.reshape(1, 28, 28, 1)
    return arr

def main():
    st.title("Handwritten Digit Recognition")
    st.write("Upload an image of a digit (0–9) and the model will predict.")

    uploaded = st.file_uploader("Upload digit image", type=["png", "jpg", "jpeg"])

    if uploaded:
        img = Image.open(uploaded)
        st.image(img, caption="Uploaded image", width=150)

        arr = preprocess_image(img)
        model = load_model()
        pred = model.predict(arr)
        digit = np.argmax(pred)

        st.write(f"### Prediction: **{digit}**")

if __name__ == "__main__":
    main()
