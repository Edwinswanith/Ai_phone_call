"""The model review only upgrades an undecided identity reply, and never blocks the call when unavailable."""

import asyncio
import json

import httpx
import pytest

from app.voice.identity_review import review_identity
from tests.conftest import make_settings

SETTINGS = dict(gemini_api_key="fixture", gemini_model="gemini-3.5-flash")


def transport(handler):
    return httpx.MockTransport(handler)


def answer(verdict: str) -> httpx.Response:
    return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": json.dumps({"verdict": verdict})}]}}]})


def review(handler, reply="Yeah Manoj is here", **settings):
    return asyncio.run(review_identity(make_settings(**(SETTINGS | settings)), transport(handler),
                                       "Manoj Kumar", "Am I speaking with Manoj Kumar?", reply))


@pytest.mark.parametrize("verdict", ["confirmed", "denied", "someone_else", "unclear"])
def test_review_returns_the_models_verdict_and_sends_only_the_exchange(verdict):
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        assert request.headers["x-goog-api-key"] == "fixture" and "key=" not in str(request.url)
        return answer(verdict)

    assert review(handler) == verdict
    sent = json.loads(seen[0]["contents"][0]["parts"][0]["text"])
    assert sent == {"named_person": "Manoj Kumar", "question": "Am I speaking with Manoj Kumar?",
                    "reply": "Yeah Manoj is here"}
    assert seen[0]["generationConfig"]["responseSchema"]["properties"]["verdict"]["enum"] == [
        "confirmed", "denied", "someone_else", "unclear"]


@pytest.mark.parametrize("handler", [
    lambda request: httpx.Response(503),
    lambda request: httpx.Response(200, json={"candidates": []}),
    lambda request: httpx.Response(200, text="not json"),
    lambda request: answer("approved"),
    lambda request: (_ for _ in ()).throw(httpx.ConnectTimeout("slow")),
])
def test_review_is_unavailable_rather_than_wrong(handler):
    assert review(handler) is None


def test_review_makes_no_request_without_a_key_or_reply():
    def unexpected(request):
        raise AssertionError("no request expected")

    assert review(unexpected, gemini_api_key="") is None
    assert review(unexpected, reply="   ") is None


def test_review_truncates_a_long_reply():
    seen = []

    def handler(request):
        seen.append(json.loads(json.loads(request.content)["contents"][0]["parts"][0]["text"])["reply"])
        return answer("unclear")

    review(handler, reply="word " * 500)
    assert len(seen[0]) == 300
