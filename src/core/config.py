import os
from dotenv import load_dotenv

load_dotenv()

# --- API Settings ---
NESTJS_BASE_API_URL = os.getenv("NESTJS_BASE_API_URL")
ORGANIZATION_ID = "ff5b99df-656a-4cdd-babb-a0083cfc028f"

# --- Face Recognition Model Settings ---
MODEL_NAME = "Facenet512"
FACE_MATCH_THRESHOLD = 0.40