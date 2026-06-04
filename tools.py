"""Vision tools: webcam capture and Groq multimodal analysis."""

from __future__ import annotations

import base64
import logging

import cv2
from dotenv import load_dotenv
from groq import Groq

from viora.config import get_settings

load_dotenv()
logger = logging.getLogger(__name__)


def capture_image() -> str:
    """
    Capture an image from the webcam and return a base64-encoded JPEG string.
    """
    for idx in range(4):
        cap = cv2.VideoCapture(idx,cv2.CAP_DSHOW )
        if cap.isOpened():
            for _ in range(10):
                cap.read()
            ret , frame = cap.read()
            cap.release()
            if not ret:
                continue
            cv2.imwrite("sample.jpg",frame)
            ret, buf = cv2.imencode('.jpeg',frame)
            if ret:
                return base64.b64encode(buf).decode('utf-8')
    raise RuntimeError("Could not open web Cam (tried indices 0-3)")



def analyze_image_with_query(query: str) -> str:
    """
    Capture webcam frame and send image + query to Groq vision API.
    """
    settings = get_settings()
    img_64 = capture_image()

    if not query or not img_64:
        return "Error: Both image and query fields are required."

    client = Groq(api_key=settings.groq_api_key or None)
    model = settings.groq_vision_model
    messages = [{
        "role" : "user",
        "content" : [
            {
                "type" : "text",
                "text" : query
            },
            {
                "type" : "image_url",
                "image_url" : {
                    "url" : f"data:image/jpeg;base64,{img_64}",
                },
            },
        ],
    }]

    chat_complition = client.chat.completions.create(
        messages = messages,
        model = model
    )

    content = chat_complition.choices[0].message.content or ""
    logger.info("vision analysis completed model=%s", model)
    return content