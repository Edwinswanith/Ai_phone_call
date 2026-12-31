"""The blind comparison of three Gemini voices, offline: its lines, its spending limit, its files and its secrecy."""

import asyncio
import csv
import json
import subprocess
import sys
import wave
from collections import Counter
from types import SimpleNamespace

import pytest
from google.genai import errors

from app.api.mira_phone import FALLBACK
from app.voice.mira_phone_identity import EMERGENCY_GUIDANCE
from app.voice.mira_recording import NOTICE
from benchmarks.mira_voice import compare
from conftest import make_settings
from test_mira_prompt_audit import no_network  # noqa: F401

OLD, FLASH, LITE = compare.MODELS


def send(out, models=None, limit=1000.0, **options):
    return asyncio.run(compare.run(make_settings(gemini_api_key="secret-key"), models or compare.scripted_models(), out, limit, pause=0, **options))


def breaking(faults):
    """The scripted voices, where `faults[model]` replaces the answers of one model."""
    usual, sent = compare.scripted_models(), Counter()

    async def generate_content_stream(**request):
        sent[request["model"]] += 1
        if fault := faults.get(request["model"]):
            return await fault(**request)
        return await usual.generate_content_stream(**request)
    return SimpleNamespace(generate_content_stream=generate_content_stream), sent


def test_the_21_lines_cover_the_plan_and_use_the_real_safety_words():
    rows = compare.cases()
    by_id = {row["id"]: row for row in rows}
    assert list(by_id) == [f"{number:02}" for number in range(1, 22)]
    assert by_id["09"]["text"] == FALLBACK and by_id["20"]["text"] == EMERGENCY_GUIDANCE and NOTICE in by_id["19"]["text"]
    assert by_id["03"]["spoken"] == by_id["05"]["spoken"] and by_id["03"]["effective"] != by_id["05"]["effective"]
    assert "Shall I book it?" in by_id["16"]["spoken"] and "Shall I cancel it?" in by_id["18"]["spoken"] and "IST" not in by_id["16"]["spoken"]
    assert by_id["21"]["effective"] == "" and all(row["effective"] == "" for row in rows if row["kind"] == "fixed")
    for row in rows:
        assert row["spoken"].isascii() and all(fact in row["spoken"] for fact in row["keep"]), row["id"]


def test_every_line_goes_to_each_model_once_and_each_model_takes_turns_at_being_first():
    order = compare.schedule(compare.cases())
    assert len(order) == 63 and len({(row["id"], model) for row, model in order}) == 63
    for place in range(3):
        assert Counter(model for _, model in order[place::3]) == {OLD: 7, FLASH: 7, LITE: 7}
    assert order == compare.schedule(compare.cases())


@pytest.mark.parametrize("arguments, words", [([], "Nothing was sent."), (["run", "--out", "x"], "Nothing was sent."),
                                              (["run", "--out", "x", "--approve", "0123456789", "--rupees", "35"], "Nothing was sent.")])
def test_without_the_approved_plan_nothing_is_sent(tmp_path, arguments, words):
    arguments = [str(tmp_path / "x") if value == "x" else value for value in arguments]
    done = subprocess.run([sys.executable, "-B", "-m", "benchmarks.mira_voice.compare", *arguments], capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert words in done.stdout + done.stderr and not (tmp_path / "x").exists()


def test_a_whole_rehearsal_saves_blind_pairs_of_sound(tmp_path):
    out = tmp_path / "first"
    assert send(out) == "Finished."
    page = compare.build_page(out, note="Test tones")
    clips = sorted(file.name for file in (out / "listen" / "clips").iterdir())
    assert len(clips) == 126 and clips[:2] == ["01-a-original.wav", "01-a-phone.wav"]
    for name, rate in (("16-b-original.wav", 24000), ("16-b-phone.wav", 8000)):
        with wave.open(str(out / "listen" / "clips" / name)) as sound:
            assert (sound.getframerate(), sound.getnchannels(), sound.getsampwidth()) == (rate, 1, 2) and sound.getnframes() > rate
    seen = page.read_text("utf-8").lower()
    assert not any(word in seen for word in ("gemini", "flash", "lite", "3.1", "3.8", "http", "answer_key")) and "secret-key" not in seen
    key = json.loads((out / "sealed" / "answer_key.json").read_text("utf-8"))
    assert all(sorted(labels.values()) == sorted(compare.MODELS) for labels in key.values())
    assert len({tuple(labels.values()) for labels in key.values()}) > 3  # A is not always the same voice.
    table = compare.report(out)
    assert f"| {LITE} | 21 | 21 | 21 | 0 | 0 | 0 | 0 |" in table and "not here until somebody has listened" in table
    assert len((out / "sealed" / "requests.csv").read_text("utf-8").splitlines()) == 64


def test_running_again_sends_nothing_twice(tmp_path):
    models, sent = breaking({})
    send(tmp_path, models, pilot=True)
    assert sum(sent.values()) == 9
    send(tmp_path, models)
    assert sum(sent.values()) == 63
    send(tmp_path, models)
    assert sum(sent.values()) == 63
    rows = compare.results(tmp_path)
    assert sum(row["first_of_session"] for row in rows) == 2 and sum(not row["warm"] for row in rows) == 6


def test_only_exactly_the_same_requests_are_reused_and_the_request_limit_holds(tmp_path, monkeypatch):
    first, second = tmp_path / "first", tmp_path / "second"
    send(first, pilot=True)
    base = make_settings(gemini_api_key="secret-key")
    monkeypatch.setattr("app.voice.mira_gemini_speech.STYLE", "Another accent, {accent}. Tone: {tone}.")
    assert compare.reuse(base, first, second) == 3 and compare.reuse(base, first, second) == 0  # Only 3.1 has no style field.
    assert {row["model"] for row in compare.results(second)} == {OLD}
    models, sent = breaking({})
    assert "limit for requests" in send(second, models, most=4, skip=("01",))
    assert sum(sent.values()) == 4 and "01" not in {row["case"] for row in compare.results(second)}
    send(second, models, pilot=True)
    assert sent[OLD] + 3 == len([row for row in compare.results(second) if row["model"] == OLD])
    assert '"id": "01"' not in compare.build_page(second, skip=("01",)).read_text("utf-8")


def test_the_spending_limit_is_checked_before_each_request(tmp_path):
    models, sent = breaking({})
    assert "spending limit" in send(tmp_path, models, limit=2.0)
    rows = compare.results(tmp_path)
    assert 0 < sum(sent.values()) < 63 and compare.spent(rows) <= 2.0
    assert "spending limit" in send(tmp_path, models, limit=2.0)  # The folder remembers what was spent.
    assert sum(sent.values()) == len(rows)


def test_a_request_that_was_cut_off_keeps_its_cost_and_is_not_sent_again(tmp_path):
    async def closed(**_request):
        raise KeyboardInterrupt

    models, sent = breaking({compare.schedule(compare.cases())[0][1]: closed})
    with pytest.raises(KeyboardInterrupt):
        send(tmp_path, models)
    row, = compare.results(tmp_path)
    assert row["status"] == "failed" and compare.spent([row]) == row["reserve"] > 0
    models, sent = breaking({})
    send(tmp_path, models)
    assert sum(sent.values()) == 62


def test_a_refused_request_stops_that_model_and_shows_a_clean_reason(tmp_path):
    async def refuse(**_request):
        raise errors.ClientError(400, {"error": {"message": "language_code en-IN is not supported for secret-key", "status": "INVALID_ARGUMENT"}})

    models, sent = breaking({LITE: refuse})
    send(tmp_path, models)
    assert sent == {OLD: 21, FLASH: 21, LITE: 1}
    row, = [row for row in compare.results(tmp_path) if row["model"] == LITE]
    assert (row["status"], row["code"], row["error"]) == ("failed", 400, "language_code en-IN is not supported for [key]")
    page = compare.build_page(tmp_path).read_text("utf-8")
    assert page.count('"there": false') == 21 and "Unavailable" in page
    assert f"| {LITE} | 21 | 1 | 0 | 1 | 0 | 20 | 1 |" in compare.report(tmp_path)
    send(tmp_path, models)
    assert sent[LITE] == 1


@pytest.mark.parametrize("code", [429, 503])
def test_a_busy_model_is_given_up_after_two_failures_and_no_voice_stands_in(tmp_path, code):
    async def busy(**_request):
        raise (errors.ClientError if code == 429 else errors.ServerError)(code, {"error": {"message": "busy"}})

    models, sent = breaking({FLASH: busy})
    send(tmp_path, models)
    assert sent == {OLD: 21, FLASH: 2, LITE: 21}
    assert not list((tmp_path / "sealed" / "sound").glob(f"*{FLASH}-*"))


def test_a_slow_voice_counts_as_a_timeout_and_stays_in_the_totals(tmp_path, monkeypatch):
    async def slow(**_request):
        await asyncio.sleep(5)

    chosen = compare.voice
    monkeypatch.setattr(compare, "voice", lambda base, model: chosen(base, model).model_copy(
        update={"mira_gemini_tts_first_audio_seconds": .05 if model == OLD else 8}))
    models, _ = breaking({OLD: slow})
    send(tmp_path, models, pilot=True)
    assert Counter(row["status"] for row in compare.results(tmp_path)) == {"completed": 6, "timed out": 2}
    table = compare.report(tmp_path)
    assert f"| {OLD} | 21 | 2 | 0 | 0 | 2 | 19 | 2 |" in table and "at least 2.5 seconds" in table


def test_the_answer_key_joins_the_scores_and_blanks_stay_blank(tmp_path):
    send(tmp_path, pilot=True)
    compare.build_page(tmp_path, pilot=True)
    key = json.loads((tmp_path / "sealed" / "answer_key.json").read_text("utf-8"))
    label = next(name for name, model in key["16"].items() if model == LITE)
    names = ["sentence", "voice", *compare.SCORES, "words", *compare.PROBLEMS, "note"]
    with (tmp_path / "scores.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, names, restval="")
        writer.writeheader()
        writer.writerow({"sentence": "16", "voice": label, "natural": 4, "words": "fail", "wrong name": "yes", "note": "Rao"})
    lines = compare.reveal(tmp_path, tmp_path / "scores.csv").splitlines()
    assert any(line.startswith(f"| {LITE} | 4.00 (n=1) | not scored |") and line.endswith("| 0 | 1 |") for line in lines)
    assert f"- Sentence 16, {LITE}: wrong name. Rao" in lines


def test_the_comparison_does_not_touch_the_phone_settings():
    base = make_settings(mira_voice_engine="elevenlabs")
    before = base.model_dump()
    chosen = compare.voice(base, LITE)
    assert base.model_dump() == before and chosen.mira_gemini_tts_model == LITE and chosen.mira_gemini_tts_first_audio_seconds == 2.5
