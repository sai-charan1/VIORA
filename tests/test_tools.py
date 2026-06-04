"""Unit tests for vision tool helpers (no API calls)."""

import base64
from unittest.mock import MagicMock, patch

import pytest

import tools


def test_capture_image_raises_when_no_camera() -> None:
    with patch("tools.cv2.VideoCapture") as mock_cap:
        mock_cap.return_value.isOpened.return_value = False
        with pytest.raises(RuntimeError, match="web Cam"):
            tools.capture_image()


def test_analyze_image_requires_query() -> None:
    with patch("tools.capture_image", return_value=base64.b64encode(b"x").decode()):
        result = tools.analyze_image_with_query("")
        assert "required" in result.lower()


@patch("tools.Groq")
@patch("tools.capture_image")
def test_analyze_image_calls_groq(mock_capture: MagicMock, mock_groq_cls: MagicMock) -> None:
    mock_capture.return_value = base64.b64encode(b"fakejpeg").decode()
    client = mock_groq_cls.return_value
    client.chat.completions.create.return_value.choices = [
        MagicMock(message=MagicMock(content="You are wearing a black shirt."))
    ]

    result = tools.analyze_image_with_query("What color is my shirt?")
    assert "shirt" in result.lower()
    client.chat.completions.create.assert_called_once()
