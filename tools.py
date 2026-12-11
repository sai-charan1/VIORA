"""Vision tools: webcam capture and Groq multimodal analysis."""

from __future__ import annotations

import base64
import logging
import os
import sys
from collections.abc import Callable

import cv2
import numpy as np
from dotenv import load_dotenv
from groq import Groq

from viora.config import get_settings

load_dotenv()
logger = logging.getLogger(__name__)

# The UI keeps the webcam open to show a live preview. Most operating systems will not let a second
# capture open the same device, so the UI registers a function that returns its latest RGB frame and
# the tool reuses it instead of opening the camera again.
_frame_provider: Callable[[], np.ndarray | None] | None = None


def set_frame_provider(fn: Callable[[], np.ndarray | None] | None) -> None:
    global _frame_provider
    _frame_provider = fn


class CameraError(RuntimeError):
    """The webcam could not be opened or read."""


def _encode_jpeg_b64(frame_bgr: np.ndarray) -> str:
    ok, buf = cv2.imencode(".jpeg", frame_bgr)
    if not ok:
        raise CameraError("Could not encode the camera frame as JPEG")
    return base64.b64encode(buf).decode("utf-8")


def _sources() -> list[int | str]:
    """Camera indices to try. VIORA_CAMERA may be an index or a video file path (useful for tests)."""
    override = os.environ.get("VIORA_CAMERA", "").strip()
    if override:
        return [int(override) if override.isdigit() else override]
    return [0, 1, 2, 3]


def capture_image() -> str:
    """Return the current camera frame as a base64 JPEG. Nothing is written to disk."""
    if _frame_provider is not None:
        rgb = _frame_provider()
        if rgb is not None:
            return _encode_jpeg_b64(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

    # DirectShow is a Windows-only backend; elsewhere let OpenCV pick.
    backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
    for source in _sources():
        cap = cv2.VideoCapture(source, backend)
        if not cap.isOpened():
            cap.release()
            continue
        try:
            frame = None
            for _ in range(10):  # let auto-exposure settle
                ok, grabbed = cap.read()
                if ok:
                    frame = grabbed
        finally:
            cap.release()
        if frame is not None:
            return _encode_jpeg_b64(frame)
    raise CameraError("Could not open web Cam (tried indices 0-3)")


def analyze_image_with_query(query: str) -> str:
    """
    Look through the webcam and answer a question about what it sees.

    Args:
        query: what the user wants to know about the scene.
    """
    if not query or not query.strip():
        return "Error: a question about the image is required."
    try:
        img_64 = capture_image()
    except CameraError as e:
        logger.warning("camera unavailable: %s", e)
        return f"I can't see anything right now: {e}."

    settings = get_settings()
    client = Groq(api_key=settings.groq_api_key or None)
    model = settings.groq_vision_model
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": query},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_64}"}},
            ],
        }
    ]
    completion = client.chat.completions.create(messages=messages, model=model)
    content = completion.choices[0].message.content or ""
    logger.info("vision analysis completed model=%s", model)
    return content
