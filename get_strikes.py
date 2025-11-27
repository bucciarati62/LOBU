from strike_utils import build_tokens

df, spot, expiry = build_tokens(root="NIFTY", count=7)

print("Spot:", spot)
print("Expiry:", expiry)
print(df.head())