"""A dialogue channel that answers and reviews, and never leaves the test."""
import json
from types import SimpleNamespace

OWN = {"id": "own", "name": "Own", "protocol": "openai", "model": "vision-x", "baseUrl": "https://own.example.invalid", "apiKey": "k"}


def answers(monkeypatch, *replies):
    """Each question gets the next of `replies`, the last one again and again: an object, a text, or an exception. Returns the questions,
    each with `text`, `files` (name to content), `media` and `seconds`."""
    from core_daemon.ai import channels, chat

    asked, left = [], list(replies)

    def question(ctx, channel, text, files=(), *, seconds, room, notes=None, media=False):
        asked.append(SimpleNamespace(text=text, files=dict(files), seconds=seconds, media=media))
        reply = left.pop(0) if len(left) > 1 else left[0]
        if isinstance(reply, BaseException):
            raise reply
        return chat.Words(reply if isinstance(reply, str) else json.dumps(reply))

    for look in ("get_active_llm_config", "get_reviewer_config"):
        monkeypatch.setattr(channels, look, lambda store, *_: OWN)
    monkeypatch.setattr(chat, "question", question)
    return asked
