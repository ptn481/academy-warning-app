import streamlit as st
import pickle
import pandas as pd

# load model
data = pickle.load(open("academic_model.pkl","rb"))
model = data["model"]
features = data["features"]

st.title("Academic Warning Prediction")

# tạo dict input
inputs = {}

for feature in features:
    inputs[feature] = st.number_input(feature, value=0)

if st.button("Predict"):

    # tạo dataframe đúng thứ tự feature
    input_df = pd.DataFrame([inputs])
    input_df = input_df[features]   # đảm bảo đúng thứ tự

    prediction = model.predict(input_df)

    if prediction[0] == 1:
        st.error("⚠ Sinh viên có nguy cơ cảnh báo học vụ")
    else:
        st.success(" Sinh viên bình thường")