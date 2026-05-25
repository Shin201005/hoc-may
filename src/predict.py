import joblib
import pandas as pd

def load_model():

    model = joblib.load("models/model.pkl")

    return model


def predict_price(model, feature_cols, input_data):

    input_df = pd.DataFrame(
        [input_data],
        columns=feature_cols
    )

    prediction = model.predict(input_df)

    return prediction[0]