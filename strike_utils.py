import numpy as np
import pandas as pd
from kiteconnect import KiteConnect
from session import get_access_token
import os
from config import API_KEY

def get_kite():
    kite = KiteConnect(api_key=API_KEY)
    kite.set_access_token(get_access_token())
    return kite

def load_instruments(path="instruments_all.csv"):
    df = pd.read_csv(path)
    df["instrument_token"] = df["instrument_token"].astype(int)
    df["strike"] = pd.to_numeric(df["strike"], errors="coerce").fillna(0.0)
    df["expiry"] = pd.to_datetime(df["expiry"], errors="coerce")
    return df

def get_index_options(root="NIFTY"):
    df = load_instruments()
    df = df[df["segment"] == "NFO-OPT"]
    df = df[df["tradingsymbol"].str.startswith(root)]
    return df

def get_nearest_expiry(df):
    df = df[df["expiry"] >= pd.Timestamp.today().normalize()]
    return df["expiry"].min()

def get_spot(kite, index_symbol="NSE:NIFTY 50"):
    data = kite.ltp(index_symbol)
    key = list(data.keys())[0]
    return data[key]["last_price"]

# Paste into strikes/strike_utils.py (replace the old pick function)
import numpy as np

def detect_strike_step(strikes):
    strikes = np.sort(np.unique(strikes))
    diffs = np.diff(strikes)
    diffs = diffs[diffs > 0]
    return int(diffs.min()) if len(diffs) else 50

def pick_strikes_around_spot(df_exp, spot, count=8):
    """
    Robust pick:
    - detect strike step (50/100)
    - round spot to nearest strike step
    - find nearest available strike in df_exp
    - return list of strikes (sorted) covering nearest +/- count_each_side
    """
    strikes = np.sort(df_exp["strike"].astype(float).unique())
    if len(strikes) == 0:
        raise RuntimeError("No strikes found for given expiry.")

    step = detect_strike_step(strikes)
    # round spot to nearest strike grid
    nearest_grid = int(round(spot / step) * step)

    # find index of the available strike closest to that grid value
    idx = int(np.abs(strikes - nearest_grid).argmin())

    # get window
    low = max(0, idx - count)
    high = min(len(strikes) - 1, idx + count)
    selected = strikes[low: high + 1]

    return selected.tolist()


def build_tokens(root="NIFTY", count=10):
    kite = get_kite()
    df_opts = get_index_options(root)
    expiry = get_nearest_expiry(df_opts)
    df_exp = df_opts[df_opts["expiry"] == expiry]

    spot = get_spot(kite)
    selected_strikes = pick_strikes_around_spot(df_exp, spot, count=count)

    df_filtered = df_exp[df_exp["strike"].isin(selected_strikes)]
    df_filtered = df_filtered.sort_values(["strike","tradingsymbol"])

    df_filtered.to_csv(f"{root}_tokens_{expiry.date()}.csv", index=False)

    return df_filtered, spot, expiry