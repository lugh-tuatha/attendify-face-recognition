import os
from dotenv import load_dotenv

if os.path.exists(".env"):
    load_dotenv()

# --- API Settings ---
NESTJS_BASE_API_URL = os.getenv("NESTJS_BASE_API_URL")
ORGANIZATION_ID = "9d9f4139-ac7d-4aa6-a2ef-bcb941e3ea96"

# --- Face Recognition Model Settings ---
MODEL_NAME = "Facenet512"
FACE_MATCH_THRESHOLD = 0.4