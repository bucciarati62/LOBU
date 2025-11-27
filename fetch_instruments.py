from kiteconnect import KiteConnect
import pandas as pd
from config import API_KEY
from session import get_access_token

kite = KiteConnect(api_key=API_KEY)
kite.set_access_token(get_access_token())

# returns a list of dicts with instrument metadata
instruments = kite.instruments()  

# convert to DataFrame and save (large file)
df = pd.DataFrame(instruments)
df.to_csv("instruments_all.csv", index=False)
print("Saved instruments_all.csv, rows:", len(df))