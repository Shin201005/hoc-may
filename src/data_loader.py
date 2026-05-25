import pandas as pd

SHEET_URL = "https://docs.google.com/spreadsheets/d/1j9mhUfiPLyWJd5ZtGKoWNRJtpx0qtOnDAvcKHvSLRhw/export?format=csv&gid=1459174971"

def load_data():
    df = pd.read_csv(SHEET_URL)
    return df