"""Webcam-based face capture and matching, using DeepFace for embeddings.

Runs the blocking DeepFace/OpenCV calls in a thread executor so they never
block the agent's asyncio event loop.
"""

import asyncio
import logging

import cv2
import numpy as np
from deepface import DeepFace

from config import FACE_DETECTOR_BACKEND, FACE_MATCH_THRESHOLD, FACE_MODEL_NAME

logger = logging.getLogger("face-id")

MODEL_NAME = FACE_MODEL_NAME
MATCH_THRESHOLD = FACE_MATCH_THRESHOLD


def _capture_frame() -> np.ndarray | None:
    """Grab a single frame from the default webcam (index 0)."""
    cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        logger.warning("Could not open webcam")
        return None
    try:
        # Discard the first few frames so auto-exposure/white-balance can settle
        for _ in range(5):
            cam.read()
        ok, frame = cam.read()
    finally:
        cam.release()
    return frame if ok else None


def _encode_face_sync(frame: np.ndarray) -> list[float] | None:
    """Detect a face in the frame and return its embedding via DeepFace."""
    try:
        results = DeepFace.represent(
            img_path=frame,  # DeepFace accepts a numpy array directly
            model_name=MODEL_NAME,
            detector_backend=FACE_DETECTOR_BACKEND,
            enforce_detection=True,
        )
    except ValueError:
        # DeepFace raises ValueError when it can't find a face in the frame
        return None

    if not results:
        return None
    return results[0]["embedding"]


async def capture_face_encoding() -> list[float] | None:
    """Capture a webcam frame off the main event loop and return a face embedding,
    or None if no camera/no face was found."""
    loop = asyncio.get_running_loop()
    frame = await loop.run_in_executor(None, _capture_frame)
    if frame is None:
        return None
    return await loop.run_in_executor(None, _encode_face_sync, frame)


def _cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    return 1 - (np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def match_encoding(
    unknown_encoding: list[float],
    known: list[tuple[int, str, list[float]]],
) -> tuple[int, str] | None:
    """Compare an encoding against known (customer_id, name, encoding) rows.

    Returns the closest (customer_id, name) match if it's within MATCH_THRESHOLD,
    otherwise None (treated as an unrecognized / new face).
    """
    if not known:
        return None

    unknown_np = np.array(unknown_encoding)
    best_match: tuple[int, str] | None = None
    best_distance = float("inf")

    for customer_id, name, encoding in known:
        distance = _cosine_distance(unknown_np, np.array(encoding))
        if distance < best_distance:
            best_distance = distance
            best_match = (customer_id, name)

    if best_match is not None and best_distance <= MATCH_THRESHOLD:
        return best_match
    return None