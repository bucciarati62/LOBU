from dotenv import load_dotenv
import os

load_dotenv()   # loads the .env file

API_KEY = os.getenv("KITE_API_KEY")
API_SECRET = os.getenv("KITE_API_SECRET")