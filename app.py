from fastapi import FastAPI, UploadFile, File
from insightface.app import FaceAnalysis
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import cv2

app = FastAPI()

face_app = FaceAnalysis(name="buffalo_s")
face_app.prepare(ctx_id=-1)

def get_embedding(image_bytes):
    img = cv2.imdecode(
        np.frombuffer(image_bytes, np.uint8),
        cv2.IMREAD_COLOR
    )

    faces = face_app.get(img)

    if len(faces) == 0:
        return None

    return faces[0].embedding


@app.post("/compare")
async def compare_faces(
    image1: UploadFile = File(...),
    image2: UploadFile = File(...)
):

    emb1 = get_embedding(await image1.read())
    emb2 = get_embedding(await image2.read())

    if emb1 is None or emb2 is None:
        return {
            "success": False,
            "message": "Face not detected"
        }

    similarity = cosine_similarity(
        [emb1],
        [emb2]
    )[0][0]

    return {
        "success": True,
        "similarity": round(float(similarity * 100), 2)
    }