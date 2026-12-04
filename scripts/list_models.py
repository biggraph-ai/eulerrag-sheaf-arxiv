#!/usr/bin/env python
"""Print the chat models your OpenAI key can use (reads OPENAI_API_KEY from the environment)."""
from openai import OpenAI

ids = sorted(m.id for m in OpenAI().models.list())
skip = ("audio", "realtime", "tts", "whisper", "embedding", "image", "dall-e", "moderation", "transcribe", "search")
for i in ids:
    if not any(s in i for s in skip):
        print(i)
