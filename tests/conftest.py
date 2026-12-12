"""Placeholder keys so modules that build API clients at import time can load in tests."""

import os

for name in ("GOOGLE_API_KEY", "GROQ_API_KEY", "ELEVEN_API_KEY"):
    os.environ.setdefault(name, "test-key")
