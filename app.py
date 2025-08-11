import streamlit as st
import numpy as np
import cv2
import tensorflow as tf
import os

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # Suppress TensorFlow logging

# Load the trained model
model = tf.keras.models.load_model("mask_model.h5")

# Title
st.title("😷 Face Mask Detection App")

# Upload image
uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Read image
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    input_image = cv2.imdecode(file_bytes, 1)

    # Show uploaded image
    st.image(input_image, channels="BGR", caption="Uploaded Image")

    # Preprocess image
    input_image_resized = cv2.resize(input_image, (128, 128))
    input_image_scaled = input_image_resized / 255.0
    input_image_reshaped = np.reshape(input_image_scaled, [1, 128, 128, 3])

    # Predict
    prediction = model.predict(input_image_reshaped)
    predicted_class = np.argmax(prediction)

    # Display result
    if predicted_class == 1:
        st.success("✅ The person is wearing a mask.")
    else:
        st.warning("⚠️ The person is NOT wearing a mask.")
