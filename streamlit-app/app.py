import streamlit as st
from pathlib import Path
from model_helper import predict

st.title("Car Damage Prediction")

uploaded_file = st.file_uploader("Choose an image of a damaged car", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image_path = Path(__file__).resolve().parent / "temp_file.jpg"
    with open(image_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
        st.image(str(image_path), caption="Uploaded Image", use_column_width=True)
        prediction = predict(image_path)
        st.info(f"Predicted Damage Type: {prediction}")
