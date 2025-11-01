# python built in modules
import asyncio
import base64
import json
from typing import Dict
from contextlib import asynccontextmanager

# external libraries
import cv2
import httpx
import numpy as np
from deepface import DeepFace
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from scipy.spatial.distance import cosine

# internal libraries/modules
from src.core import config

ATTENDEE_CACHE: Dict[str, dict] = {}
MODEL = None

class ImageRequest(BaseModel):
    imageAsDataUrl: str

@asynccontextmanager
async def lifespan(app: FastAPI):
    """This function runs when the FastAPI application starts."""
    global MODEL
    MODEL = load_model()
    asyncio.create_task(warm_cache_safe())
    yield
    print("App shutting down... releasing resources.")

app = FastAPI(
    title="Face Recognition API",
    description="A microservice to handle face recognition for the Attendify project.",
    lifespan=lifespan
)

def load_model():
    """Load DeepFace model safely."""
    try:
        print("Loading DeepFace model...")
        model = DeepFace.build_model("VGG-Face")
        print("Model loaded successfully.")
        return model
    except Exception as e:
        print("Failed to load model:", e)
        return None

async def warm_cache_safe():
    """Fetch attendees from API and cache embeddings safely."""
    global ATTENDEE_CACHE
    api_url = f"{config.NESTJS_BASE_API_URL}attendees/organization/{config.ORGANIZATION_ID}/for-recognition"
    # api_url = f"http://localhost:8000/api/v2/employees/recognition"
    try:
        print("Fetching attendees for recognition...")
        async with httpx.AsyncClient(timeout=30) as client:
            response = await client.get(api_url)
            response.raise_for_status()
            payload = response.json()
            attendees = payload.get("data", [])

        ATTENDEE_CACHE = {
            attendee["id"]: attendee for attendee in attendees if attendee.get("embedding")
        }

        print(f"Cached {len(ATTENDEE_CACHE)} attendees.")
    except Exception as e:
        print(f"FATAL: Could not fetch attendee cache from NestJS. Error: {e}")
        await asyncio.sleep(60)

def base64_to_array(base64_str: str):
    """Decodes a base64 string to a NumPy array for OpenCV/DeepFace."""
    if "," in base64_str:
        base64_str = base64_str.split(",")[1]

    img_bytes = base64.b64decode(base64_str)
    nparr = np.frombuffer(img_bytes, np.uint8)
    img_np = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    return img_np

def generate_embedding(image_path):
    embedding_obj = DeepFace.represent(
        img_path=image_path,
        model_name=config.MODEL_NAME,
        enforce_detection=True,
    )

    embedding = embedding_obj[0]["embedding"]
    print(json.dumps(embedding))

@app.get("/health")
async def health():
    return {"status": "ok"}

@app.post("/recognize-base64")
async def recognize(request_data: ImageRequest):
    global MODEL, ATTENDEE_CACHE

    if MODEL is None:
        MODEL = load_model()

    if not ATTENDEE_CACHE:
        print("Cache empty — warming now.")
        await warm_cache_safe()

    try:
        img_np = base64_to_array(request_data.imageAsDataUrl)

        try:
            embedding_obj = DeepFace.represent(
                img_path=img_np,
                model_name=config.MODEL_NAME,
                enforce_detection=True,
            )
        except ValueError:
            return {
                "verified": False,
                "message": "No face detected. Please try again.",
            }

        live_embedding = np.array(embedding_obj[0]["embedding"])

        best_match_attendee = None
        min_distance = 1.0

        for attendee in ATTENDEE_CACHE.values():
            saved_embedding = np.array(attendee["embedding"])
            distance = cosine(live_embedding, saved_embedding)

            if distance < min_distance:
                min_distance = distance
                best_match_attendee = attendee

        if min_distance < config.FACE_MATCH_THRESHOLD:
            return {
                "verified": True,
                "attendee_id": best_match_attendee["id"],
                "first_name": best_match_attendee["first_name"],
                "last_name": best_match_attendee["last_name"],
                "distance": float(min_distance)
            }
        else:
            return {
                "verified": False,
                "message": "Unrecognized attendee.",
                "closest_match_distance": float(min_distance),
            }
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
