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


# --- real capture from a video file standing in for a camera -----------------

import shutil  # noqa: E402
import subprocess  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402


@pytest.fixture()
def fake_camera(tmp_path, monkeypatch):
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not installed")
    clip = tmp_path / "cam.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=red:s=160x120:d=1:r=10",
            "-pix_fmt",
            "yuv420p",
            str(clip),
        ],
        check=True,
        capture_output=True,
    )
    monkeypatch.setenv("VIORA_CAMERA", str(clip))
    return clip


def _decode(b64: str) -> np.ndarray:
    return cv2.imdecode(np.frombuffer(base64.b64decode(b64), np.uint8), cv2.IMREAD_COLOR)


def test_capture_reads_a_real_frame_and_writes_nothing_to_disk(
    fake_camera, tmp_path, monkeypatch
) -> None:
    monkeypatch.chdir(tmp_path)
    img = _decode(tools.capture_image())
    assert img.shape[:2] == (120, 160)
    b, g, r = img.reshape(-1, 3).mean(axis=0)
    assert r > 150 and g < 90 and b < 90  # the red test clip, so colour order is right
    assert not (tmp_path / "sample.jpg").exists()


def test_capture_prefers_the_ui_preview_frame(monkeypatch) -> None:
    monkeypatch.setenv(
        "VIORA_CAMERA", "/nonexistent.mp4"
    )  # would fail if the tool tried to open it
    blue_rgb = np.zeros((60, 80, 3), np.uint8)
    blue_rgb[..., 2] = 255
    tools.set_frame_provider(lambda: blue_rgb)
    try:
        img = _decode(tools.capture_image())
    finally:
        tools.set_frame_provider(None)
    b, g, r = img.reshape(-1, 3).mean(axis=0)
    assert b > 200 and r < 60


def test_missing_camera_gives_a_spoken_friendly_answer(monkeypatch) -> None:
    monkeypatch.setenv("VIORA_CAMERA", "/nonexistent.mp4")
    out = tools.analyze_image_with_query("what do you see?")
    assert "can't see" in out.lower()


def test_dshow_only_requested_on_windows(monkeypatch) -> None:
    seen = []

    class Cap:
        def __init__(self, src, backend):
            seen.append(backend)

        def isOpened(self):
            return False

        def release(self):
            pass

    monkeypatch.setattr(tools.cv2, "VideoCapture", Cap)
    monkeypatch.delenv("VIORA_CAMERA", raising=False)
    monkeypatch.setattr(tools.sys, "platform", "linux")
    with pytest.raises(tools.CameraError):
        tools.capture_image()
    assert set(seen) == {tools.cv2.CAP_ANY}
