# python built in modules
import asyncio
import base64
import json
import logging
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

ATTENDEE_CACHE = []
CACHE_LOCK = asyncio.Lock()

async def _fetch_and_cache_attendees():
    global ATTENDEE_CACHE
    api_url = f"{config.NESTJS_BASE_API_URL}attendees/organization/{config.ORGANIZATION_ID}/for-recognition"

    try:
        async with httpx.AsyncClient() as client:
            response = await client.get(api_url)
            attendees = response.json()
            async with CACHE_LOCK:
                ATTENDEE_CACHE = attendees["data"]
            print(f"Successfully cached {len(ATTENDEE_CACHE)} attendees.")
            return ATTENDEE_CACHE
    except httpx.RequestError as e:
        logging.critical(f"FATAL: Could not fetch attendee cache from NestJS. Error: {e}")
        raise e

@asynccontextmanager
async def lifespan(app: FastAPI):
    """This function runs when the FastAPI application starts."""
    print("App is starting up...")
    DeepFace.build_model(config.MODEL_NAME)
    print("Face recognition model loaded.")
    await _fetch_and_cache_attendees()
    yield

app = FastAPI(
    title="Face Recognition API",
    description="A microservice to handle face recognition for the Attendify project.",
    lifespan=lifespan
)

class ImageRequest(BaseModel):
    imageAsDataUrl: str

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
        enforce_detection=True
    )

    embedding = embedding_obj[0]["embedding"]
    print(json.dumps(embedding))

@app.post("/recognize-base64")
async def recognize(request_data: ImageRequest):
    try:
        img_np = base64_to_array(request_data.imageAsDataUrl)
        embedding_obj = DeepFace.represent(
            img_path=img_np,
            model_name=config.MODEL_NAME,
            enforce_detection=True
        )
        live_embedding = np.array(embedding_obj[0]["embedding"])

        best_match_attendee = None
        min_distance = 1.0

        async with CACHE_LOCK:
            for attendee in ATTENDEE_CACHE:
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
