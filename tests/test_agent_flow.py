"""
Agent and voice-turn flow tests with a scripted chat model and fake devices.

A fake chat model asks the agent to call `analyze_image_with_query`; the tool grabs a frame from
the registered frame provider and sends it to a mocked Groq client. The UI turn is run with a fake
recorder, transcriber and speech service. No camera, microphone or API key is used, so these tests
do not show that Gemini, Groq or ElevenLabs accept the requests.
"""

from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langgraph.prebuilt import create_react_agent

import tools


class ToolCallingFake(GenericFakeChatModel):
    def bind_tools(self, *_, **__):
        return self


def scripted_agent():
    replies = iter(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "analyze_image_with_query",
                        "args": {"query": "what color is my shirt"},
                        "id": "c1",
                    }
                ],
            ),
            AIMessage(content="Black. Very classic."),
        ]
    )
    return create_react_agent(
        model=ToolCallingFake(messages=replies), tools=[tools.analyze_image_with_query]
    )


@pytest.fixture(autouse=True)
def reset_provider():
    yield
    tools.set_frame_provider(None)


def test_agent_calls_vision_tool_and_answers():
    frame = np.full((48, 64, 3), 200, dtype=np.uint8)
    tools.set_frame_provider(lambda: frame)
    with patch("tools.Groq") as groq_cls:
        create = groq_cls.return_value.chat.completions.create
        create.return_value.choices = [MagicMock(message=MagicMock(content="A black shirt."))]
        out = scripted_agent().invoke(
            {"messages": [{"role": "user", "content": "what color is my shirt"}]}
        )
        sent = create.call_args.kwargs["messages"][0]["content"]
    assert out["messages"][-1].content == "Black. Very classic."
    assert any(m.type == "tool" and "black shirt" in m.content.lower() for m in out["messages"])
    assert sent[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")


def test_tool_reports_missing_camera_instead_of_crashing():
    tools.set_frame_provider(lambda: None)
    with patch("tools.cv2.VideoCapture") as cap:
        cap.return_value.isOpened.return_value = False
        text = tools.analyze_image_with_query("what do you see")
    assert "can't see anything" in text.lower()


def test_voice_turn_updates_chat_and_writes_reply_audio(tmp_path, monkeypatch):
    import main

    monkeypatch.chdir(tmp_path)
    spoken = {}
    monkeypatch.setattr(main, "record_audio", lambda file_path: None)
    monkeypatch.setattr(main, "transcribe_with_groq", lambda path: "what is in front of me")
    monkeypatch.setattr(main, "ask_agent", lambda user_query: "A mug.")
    monkeypatch.setattr(
        main,
        "text_to_speech_with_elevenlabs",
        lambda input_text, output_filepath: spoken.update(text=input_text, path=output_filepath),
    )
    history, status = main.process_single_turn([])
    assert status == ""
    assert history[-2]["role"] == "user" and "in front of me" in history[-2]["content"]
    assert history[-1]["content"].endswith("A mug.")
    assert spoken["text"] == "A mug."


def test_voice_turn_handles_silence_and_goodbye(monkeypatch):
    import main

    monkeypatch.setattr(main, "record_audio", lambda file_path: None)
    monkeypatch.setattr(main, "transcribe_with_groq", lambda path: "")
    _, status = main.process_single_turn([])
    assert "didn't catch" in status.lower()
    monkeypatch.setattr(main, "transcribe_with_groq", lambda path: "Goodbye")
    _, status = main.process_single_turn([])
    assert "goodbye" in status.lower()


def test_ui_builds_and_has_expected_controls():
    import gradio as gr

    import main

    buttons = {b.value for b in main.demo.blocks.values() if isinstance(b, gr.Button)}
    assert {"Start Camera", "Stop Camera", "\U0001f3a4 Record & Ask", "Clear Chat"} <= buttons
