import os
import streamlit as st
import pandas as pd

from src.data_loader import load_data
from src.preprocess import clean_data
from src.model import train_model
from src.evaluate import evaluate_model
from src.predict import predict_price
from src.visualization import plot_prediction

st.set_page_config(
    page_title="Du doan gia xang",
    layout="wide"
)

st.title("Du doan gia xang bang Linear Regression")

os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

df = load_data()
df = clean_data(df)

st.subheader("Dataset")
st.dataframe(df)

# st.write("Cac cot dang co:", df.columns.tolist())

expected_cols = [
    "Gia dau Brent (USD/thung)",
    "Cung xang dau VN (trieu m3)",
    "Nhu cau tieu thu (trieu m3)",
    "Thue BVMT (VND/lit)",
    "Thue nhap khau (%)",
    "VAT (%)",
    "Gia xang RON95 (VND/lit)"
]

numeric_cols = [col for col in expected_cols if col in df.columns]

if "Gia xang RON95 (VND/lit)" not in numeric_cols:
    st.error("Dang doc sai sheet hoac thieu cot Gia xang RON95 (VND/lit). Kiem tra lai gid trong data_loader.py.")
    st.stop()

for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.dropna(subset=numeric_cols)

st.subheader("Ma tran tuong quan")
st.dataframe(df[numeric_cols].corr())

st.sidebar.header("Cau hinh model")

target_col = st.sidebar.selectbox(
    "Cot can du doan",
    numeric_cols,
    index=numeric_cols.index("Gia xang RON95 (VND/lit)")
)

feature_options = [col for col in numeric_cols if col != target_col]

default_features = [
    col for col in [
        "Gia dau Brent (USD/thung)",
        "Cung xang dau VN (trieu m3)",
        "Nhu cau tieu thu (trieu m3)",
        "Thue BVMT (VND/lit)",
        "Thue nhap khau (%)",
        "VAT (%)"
    ]
    if col in feature_options
]

feature_cols = st.sidebar.multiselect(
    "Cot dau vao",
    feature_options,
    default=default_features
)

if st.sidebar.button("Train Model"):

    if len(feature_cols) == 0:
        st.error("Hay chon it nhat 1 cot dau vao")

    else:
        model, X_test, y_test, y_pred = train_model(
            df,
            feature_cols,
            target_col
        )

        st.session_state["model"] = model
        st.session_state["feature_cols"] = feature_cols

        mae, mse, rmse, r2, mape = evaluate_model(
            y_test,
            y_pred
        )

        st.subheader("Do do danh gia")

        c1, c2, c3, c4, c5 = st.columns(5)

        c1.metric("MAE", round(mae, 2))
        c2.metric("MSE", round(mse, 2))
        c3.metric("RMSE", round(rmse, 2))
        c4.metric("R2", round(r2, 4))
        c5.metric("MAPE", f"{round(mape, 2)}%")

        result_df = pd.DataFrame({
            "Gia that": y_test.values,
            "Gia du doan": y_pred,
            "Sai so": y_test.values - y_pred
        })

        result_df.to_csv(
            "outputs/predictions.csv",
            index=False
        )

        st.subheader("Bang ket qua")
        st.dataframe(result_df)

        st.subheader("Bieu do gia that va gia du doan")

        fig = plot_prediction(result_df)
        st.pyplot(fig)

st.subheader("Du doan thu cong")

selected_features = st.session_state.get("feature_cols", feature_cols)

with st.form("manual_predict_form"):

    input_data = []

    for col in selected_features:
        value = st.number_input(col)
        input_data.append(value)

    submitted = st.form_submit_button("Du doan")

    if submitted:

        if "model" not in st.session_state:
            st.error("Hay train model truoc")

        else:
            prediction = predict_price(
                st.session_state["model"],
                selected_features,
                input_data
            )

            st.success(
                f"Gia du doan: {prediction:,.2f} VND/lit"
            )