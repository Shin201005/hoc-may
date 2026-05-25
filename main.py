from src.data_loader import load_data
from src.preprocess import clean_data
from src.model import train_model
from src.evaluate import evaluate_model

df = load_data()

df = clean_data(df)

feature_cols = [
    "Gia dau Brent (USD/thung)",
    "Thue BVMT (VND/lit)",
    "Thue nhap khau (%)"
]

target_col = "Gia xang RON95 (VND/lit)"

model, X_test, y_test, y_pred = train_model(
    df,
    feature_cols,
    target_col
)

mae, mse, rmse, r2 = evaluate_model(
    y_test,
    y_pred
)

print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)
print("R2:", r2)