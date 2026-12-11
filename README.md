<p align="center">
  <h1 align="center">🤖 VIORA</h1>
  <p align="center"><strong>Vision-enabled multimodal AI agent with voice I/O</strong></p>
  <p align="center">
    LangGraph · Gemini · Groq Vision · Whisper · Gradio
  </p>
</p>

---

## Problem statement

Most assistants are text-only. Real-world help often requires **seeing** (webcam), **hearing** (speech), and **responding** naturally. VIORA combines multimodal perception, agentic tool use, and voice output in one open, customizable stack.

## Features

- **ReAct agent** (LangGraph) with vision tool calling
- **Speech-to-text** via Groq Whisper
- **Text-to-speech** via ElevenLabs (with gTTS fallback)
- **Live webcam** analysis with Groq LLaMA 4 Vision
- **Gradio UI** for chat + camera streaming
- **Typed configuration** via `pydantic-settings`
- **CI** with mocked API tests (no keys in CI)

## Architecture

```mermaid
flowchart TB
    U[User Voice] --> STT[Groq Whisper STT]
    STT --> A[LangGraph ReAct Agent]
    A -->|vision query| V[Webcam + Groq Vision]
    A --> R[Text Response]
    R --> TTS[ElevenLabs TTS]
    TTS --> UI[Gradio UI]
```

| Layer | Technology |
|-------|------------|
| Agent | LangGraph + Gemini 2.0 Flash |
| Vision tool | OpenCV + Groq multimodal |
| STT | Groq `whisper-large-v3` |
| TTS | ElevenLabs / gTTS |
| UI | Gradio |

## Installation

```bash
git clone https://github.com/sai-charan1/VIORA.git
cd VIORA
python -m venv .venv && source .venv/bin/activate
pip install -e .
cp .env.example .env
```

Microphone capture uses PyAudio, which needs the PortAudio system library. It is an optional extra so the base install works without it:

```bash
sudo apt-get install portaudio19-dev   # macOS: brew install portaudio
pip install -e ".[mic]"
```

Gradio is pinned below 6 because the chat UI uses the `type="messages"` Chatbot API.

## Quickstart

```bash
# Launch full UI (mic + webcam + agent)
python main.py
```

Open **http://localhost:7860**

## Usage examples

| Query | Modality | Behavior |
|-------|----------|----------|
| "What color shirt am I wearing?" | Vision | Calls `analyze_image_with_query` |
| "What is 5 + 2?" | Text | Direct LLM answer |
| "Who is the PM of India?" | Text | LLM knowledge (add search tool in roadmap) |

## Tests

```bash
pip install -e ".[dev]"   # or: pip install pytest ruff
pytest -q                 # 8 tests
```

What they cover: settings defaults; the vision tool against a real video file standing in for a camera (set `VIORA_CAMERA` to a file path; checks the frame is decoded with correct colours and nothing is written to disk); reuse of the UI preview frame; the no-camera message; platform-correct camera backend; and the Groq call with a mocked client.

## Camera notes

- The UI keeps the webcam open for the live preview, and the vision tool reuses that frame instead of opening the device a second time (a second open fails on most systems).
- `VIORA_CAMERA` selects a camera index or a video file. Default: try indices 0 to 3.
- Captured frames are sent to Groq for analysis and are not saved locally.
- The app listens on `127.0.0.1` by default. Set `VIORA_HOST=0.0.0.0` to expose it.

## Known limits

- **Not run end to end in the environment this was built in.** There was no camera, microphone or API keys, so the LangGraph agent, Gemini, Groq vision and speech, ElevenLabs and the Gradio UI were not exercised. Only the vision tool and configuration have automated tests.
- No latency figures are published; none were measured.
- No conversation memory: each question is answered independently.

## Roadmap

- [ ] Conversation memory (LangGraph checkpointing)
- [ ] Web search tool (Serper / Tavily)
- [ ] Streaming TTS
- [ ] Docker + Hugging Face Spaces deploy
- [ ] Token/cost tracking per session

## Project structure

```
VIORA/
├── viora/config.py      # Settings
├── ai_agent.py          # LangGraph agent
├── tools.py             # Vision tool
├── speech_to_text.py    # STT
├── text_to_speech.py    # TTS
├── main.py              # Gradio app
└── tests/
```

## Screenshots

Not included: the UI could not be run with a camera in the build environment.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). MIT [LICENSE](LICENSE).
