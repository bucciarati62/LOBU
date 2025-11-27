import pandas as pd

def load_instruments(path="instruments_all.csv"):
    df = pd.read_csv(path)
    df["instrument_token"] = df["instrument_token"].astype(int)
    df["strike"] = pd.to_numeric(df["strike"], errors="coerce").fillna(0.0)
    df["expiry"] = pd.to_datetime(df["expiry"], errors="coerce")
    return df