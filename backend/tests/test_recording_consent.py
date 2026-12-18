import pytest

from app.voice.recording_consent import spoken_decision, stops_recording


@pytest.mark.parametrize("text", ["Yes, you can record.", "ஆமாம், சேமிக்கலாம்", "Aama, record pannunga!"])
def test_explicit_agreement_in_each_language(text):
    assert spoken_decision(text) == "granted"


@pytest.mark.parametrize("text", ["No, thank you.", "இல்லை, பதிவு செய்ய வேண்டாம்", "Illa, record panna vendam."])
def test_explicit_refusal_in_each_language(text):
    assert spoken_decision(text) == "declined"


@pytest.mark.parametrize("text", ["", "Okay", "Yeah maybe", "Yes, but only afterward", "Is it okay?", "சரி", "I said yes earlier"])
def test_silence_and_ambiguous_speech_cannot_authorize(text):
    assert spoken_decision(text) == "unclear"


@pytest.mark.parametrize("text", ["Please stop recording", "பதிவை நிறுத்துங்கள்", "Recording stop pannunga", "Don’t record me anymore."])
def test_explicit_request_stops_recording(text):
    assert stops_recording(text)


@pytest.mark.parametrize("text", ["Do not stop recording", "How can I stop recording?", "Yes", "No", "I want to record this"])
def test_recording_mentions_are_not_stop_requests(text):
    assert not stops_recording(text)
