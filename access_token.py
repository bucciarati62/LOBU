from kiteconnect import KiteConnect
import json
from config import API_KEY, API_SECRET

kite = KiteConnect(api_key=API_KEY)

print("Open this URL in your browser and login: ")
print(kite.login_url())

request_token = input("Paste request_token from redirect URL: ").strip()

session = kite.generate_session(request_token, api_secret=API_SECRET)

save_data = {
    "access_token": session["access_token"],
    "public_token": session["public_token"],
}

with open("kite_session.json", "w") as f:
    json.dump(save_data, f)

print("Saved kite_session.json")