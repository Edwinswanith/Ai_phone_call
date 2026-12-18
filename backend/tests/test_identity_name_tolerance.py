"""The identity gate accepts the candidate's own name as a recognizer hears it, and nothing looser."""

import pytest

from app.api.sana_microphone import web_call
from app.voice import pipeline
from app.voice.deepgram_speech import FluxSpeech
from app.voice.interview import IdentityWindow, resembles_candidate, similar_name, spoken_candidate_name
from tests.conftest import make_settings

NAME = "Manoj Kumar R M"
APPLICATION = {"candidate_name": NAME, "role": "Full Stack Developer", "job_description": "Screen for API work.",
               "resume_text": "Manoj Kumar R M builds APIs.", "target_duration_seconds": 180}


def call_for(**settings):
    return web_call(make_settings(deepgram_api_key="fixture", gemini_api_key="fixture",
                                  gemini_model="gemini-3.5-flash", **settings), APPLICATION)


@pytest.mark.parametrize(("name", "spoken"), [
    ("Manoj Kumar R M", "Manoj Kumar"), ("Vikram Kumar U.", "Vikram Kumar"), ("S. Priya", "Priya"),
    ("Anika Rao", "Anika Rao"), ("R M", "R M"), ("Asha", "Asha"),
])
def test_identity_question_drops_edge_initials(name, spoken):
    assert spoken_candidate_name(name) == spoken


def test_identity_question_asks_with_the_plain_name():
    assert call_for().interview.gate_prompt().endswith("Am I speaking with Manoj Kumar?")


@pytest.mark.parametrize(("heard", "expected", "similar"), [
    ("manas", "manoj", True), ("mano", "manoj", True), ("manu", "manoj", True), ("manoj", "manoj", True),
    ("manish", "manoj", False), ("mohan", "manoj", False), ("ravi", "manoj", False), ("ma", "manoj", False),
    ("kumar", "manoj", False),
])
def test_similar_name_allows_only_a_near_miss(heard, expected, similar):
    assert similar_name(heard, expected) is similar


@pytest.mark.parametrize(("spoken", "matches"), [
    ("manas", True), ("manoj kumar", True), ("manas kumar", True), ("manoj kumar aram", True),
    ("kumar", True), ("kumar manoj", True), ("r m manoj kumar", True), ("manoj r", True),
    ("manoj das", False), ("manoj kumar v", False), ("manoj kumar is", False), ("manoj is my brother", False),
    ("manoj kumar das", False), ("ravi", False), ("", False),
])
def test_resembles_candidate_rejects_other_people(spoken, matches):
    assert resembles_candidate(spoken, NAME) is matches


@pytest.mark.parametrize(("reply", "decision"), [
    ("Yeah. Manas here.", "yes"), ("Yes. Manoj here.", "yes"), ("Yeah, Manoj Kumar Aram", "yes"),
    ("Yes, this is Manas.", "yes"), ("Manoj here. Yes.", "yes"), ("Yes.", "yes"),
    ("Yes. Ravi here.", "unclear"), ("Yes, this is Manoj Das.", "unclear"), ("Yes. Sorry, I'm Manoj Das.", "unclear"),
    ("Yeah. Manoj is here.", "yes"), ("Yeah, I'm Kumar.", "yes"), ("I'm Manoj.", "yes"), ("This is Kumar.", "yes"),
    ("Manas here", "yes"), ("Yes, R M Manoj Kumar.", "yes"),
    ("Yes, Manoj is my brother.", "unclear"), ("Manoj is not here.", "unclear"), ("I'm Ravi.", "unclear"),
    ("Yes, I'm his brother Kumar.", "unclear"), ("Manoj Kumar", "unclear"),
    ("No, this is Manas", "no"), ("Yes. Manoj here. No, wrong number.", "no"),
])
def test_identity_reply_confirms_once_unless_another_name_is_given(reply, decision):
    assert call_for().interview.assess_opening(reply).decision.kind == decision


def test_full_name_confirmation_accepts_a_misheard_name():
    state = call_for().interview
    state.identity_name_required = True
    assert state.assess_opening("Manas Kumar").decision.kind == "yes"
    assert state.assess_opening("Manoj Kumar Aram").decision.kind == "yes"
    assert state.assess_opening("Manoj Das").decision.kind == "unclear"
    assert state.assess_opening("Yes").decision.kind == "unclear"


@pytest.mark.parametrize("enabled", [False, True])
def test_candidate_name_keyterms_are_opt_in(enabled):
    call = call_for(sana_name_keyterm=enabled)
    settings = make_settings(deepgram_api_key="fixture", gemini_api_key="fixture", gemini_model="gemini-3.5-flash",
                             sana_name_keyterm=enabled)
    stt, *_ = pipeline.build_services(settings, call, FluxSpeech(settings))
    assert stt._build_connect_kwargs().get("keyterm", []) == (["Manoj", "Kumar"] if enabled else [])


def early_answer_stt(*, seconds_before_question_end: float, confirmed: bool = True):
    """One second of reply audio that starts before the identity question finished playing."""
    call = call_for()
    settings = make_settings(deepgram_api_key="fixture", gemini_api_key="fixture", gemini_model="gemini-3.5-flash")
    stt, *_ = pipeline.build_services(settings, call, FluxSpeech(settings))
    state = call.interview
    state.gate_prompt_id, sent_at = 1, 100.0
    state.identity_window = IdentityWindow(200.0, checkpoint=(sent_at, 7), tail_confirmed=confirmed)
    state.gate_played_at, state.gate_question_heard = sent_at + .04, True
    start = sent_at - seconds_before_question_end
    for index in range(50):
        received = start + index * .02
        stt._gate_audio.append(pipeline.GateAudioSpan(index * 160, (index + 1) * 160, received, 1,
                                                       received >= state.gate_played_at, False, generation=7))
    return stt


def test_answer_overlapping_the_end_of_the_identity_question_is_kept():
    assert early_answer_stt(seconds_before_question_end=.4).gate_position(0.0, 1.0) == {
        "sana_gate_prompt": 1, "sana_audio_received_at": 99.6, "sana_gate_generation": (7, 7), "sana_identity_early": True,
    }


def test_speech_well_before_the_question_ends_is_still_discarded():
    assert early_answer_stt(seconds_before_question_end=2.5).gate_position(0.0, .5)["sana_gate_discard"] == "before_prompt"
    unconfirmed = early_answer_stt(seconds_before_question_end=.4, confirmed=False)
    assert unconfirmed.gate_position(0.0, 1.0)["sana_gate_discard"] == "before_prompt"


@pytest.mark.parametrize(("text", "kept"), [
    ("Yeah. Manas here.", True), ("Yes", True),
    # Without an explicit yes, early audio may be the question's own echo, so the name alone never confirms.
    ("Manoj Kumar", False), ("speaking with Manoj Kumar", False),
])
def test_early_identity_answer_needs_an_explicit_yes(monkeypatch, text, kept):
    import asyncio

    from deepgram.listen.v1.types import ListenV1Results
    from pipecat.frames.frames import TranscriptionFrame

    pushed = []

    async def capture(_stt, frame, direction=None):
        pushed.append(frame)

    monkeypatch.setattr(pipeline.DeepgramSTTService, "push_frame", capture)
    stt = early_answer_stt(seconds_before_question_end=.4)
    result = ListenV1Results.model_construct(
        start=0.0, duration=1.0, is_final=True, speech_final=True,
        channel={"alternatives": [{"transcript": text, "languages": [], "words": [{"start": 0.0, "end": 1.0}]}]})
    asyncio.run(stt.push_frame(TranscriptionFrame(text, "candidate", "2026-01-01T00:00:00Z", result=result)))
    assert (pushed[0].metadata.get("sana_gate_discard") is None) is kept
