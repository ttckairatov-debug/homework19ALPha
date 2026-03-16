import streamlit as st
import numpy as np
import joblib

# Заголовок приложения
st.title("BMW Revenue Prediction")
st.write("Введите показатели для предсказания класса выручки (высокая / низкая)")

# Загрузка модели и scaler
@st.cache_resource
def load_model():
    model = joblib.load("model.joblib")
    scaler = joblib.load("scaler.joblib")
    return model, scaler

model, scaler = load_model()

# Поля ввода для всех признаков
units = st.number_input("Units Sold (количество проданных авто)", min_value=0, step=1000)
price = st.number_input("Average Price EUR (средняя цена в евро)", min_value=0.0, step=1000.0)
bev = st.number_input("BEV Share (доля электромобилей, от 0 до 1)", min_value=0.0, max_value=1.0, step=0.01)
premium = st.number_input("Premium Share (доля премиум, от 0 до 1)", min_value=0.0, max_value=1.0, step=0.01)
gdp = st.number_input("GDP Growth (рост ВВП, в %)", value=0.0, step=0.1)
fuel = st.number_input("Fuel Price Index (индекс цен на топливо)", value=0.0, step=0.1)

if st.button("Predict Revenue Class"):
    # Формируем массив признаков в правильном порядке
    input_data = np.array([[units, price, bev, premium, gdp, fuel]])
    # Масштабируем
    input_scaled = scaler.transform(input_data)
    # Предсказание
    prediction = model.predict(input_scaled)[0]
    if prediction == 1:
        st.success("✅ High Revenue (высокая выручка)")
    else:
        st.warning("⚠️ Low Revenue (низкая выручка)")
