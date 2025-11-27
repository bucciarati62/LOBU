import json

def load_session():
    with open("kite_session.json") as f:
        return json.load(f)

def get_access_token():
    return load_session()["access_token"]

def get_public_token():
    return load_session()["public_token"]