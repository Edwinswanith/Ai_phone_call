"""The opening gate decides promptly on a real microphone, where the room is never perfectly silent."""

import struct

from app.voice.interview import InterviewGateReply

QUIET = struct.pack("<160h", *([40] * 160))
LOUD = struct.pack("<160h", *([4000] * 160))


def feed(reply: InterviewGateReply, start: float, packets: list[bytes]) -> float:
    current = start
    for packet in packets:
        reply.observe_audio(packet, current)
        current += .02
    return current


def answered(reply: InterviewGateReply, at: float) -> None:
    reply.add_final((0.0, .4), .4, "yes", at)


def test_isolated_noise_does_not_restart_the_quiet_timer():
    reply = InterviewGateReply()
    current = feed(reply, 10.0, [LOUD] * 20)
    answered(reply, current)
    # Seventy quiet packets with a click or two every half second, as a laptop microphone delivers.
    noisy_room = ([QUIET] * 24 + [LOUD]) * 2 + [QUIET] * 20
    current = feed(reply, current, noisy_room)
    assert reply.quiet(current) and reply.silent(current)


def test_sustained_speech_still_holds_the_decision():
    reply = InterviewGateReply()
    current = feed(reply, 10.0, [LOUD] * 20)
    answered(reply, current)
    current = feed(reply, current, [QUIET] * 30 + [LOUD] * 5 + [QUIET] * 40)
    assert not reply.silent(current)  # The candidate spoke again after the final. Wait for those words.


def test_settled_reply_decides_despite_continuous_noise():
    reply = InterviewGateReply()
    current = feed(reply, 10.0, [LOUD] * 20)
    answered(reply, current)
    current = feed(reply, current, [LOUD] * 50)
    assert not reply.settled(current) and not reply.silent(current)
    current = feed(reply, current, [LOUD] * 30)
    assert reply.settled(current)  # 1.6 s of noise, yet the recognizer reported no further words.


def test_settled_waits_for_words_the_recognizer_is_still_hearing():
    reply = InterviewGateReply()
    current = feed(reply, 10.0, [LOUD] * 20)
    answered(reply, current)
    reply.observe_interim(1.2, current + 1.0)
    current = feed(reply, current, [QUIET] * 100)
    assert not reply.settled(current)


def test_settled_needs_audio_to_keep_arriving():
    reply = InterviewGateReply()
    current = feed(reply, 10.0, [LOUD] * 20)
    answered(reply, current)
    assert not reply.settled(current + 5)  # A stalled line proves nothing.
    current = feed(reply, current + 5, [QUIET] * 100)
    assert not reply.settled(current)  # Evidence from before the gap is not trusted either.


def test_finalize_is_requested_once_after_a_short_quiet():
    reply = InterviewGateReply()
    current = feed(reply, 10.0, [LOUD] * 20)
    reply.observe_interim(.4, current)
    assert not reply.needs_finalize(current)
    current = feed(reply, current, [QUIET] * 30)
    assert reply.needs_finalize(current)
    reply.finalize_requested_end = reply.pending_word_end
    assert not reply.needs_finalize(current)
    answered(reply, current)
    assert not reply.needs_finalize(current)


def test_finalize_is_requested_in_a_noisy_room_once_words_stop_arriving():
    reply = InterviewGateReply()
    current = feed(reply, 10.0, [LOUD] * 20)
    reply.observe_interim(.4, current)
    current = feed(reply, current, [LOUD] * 30)
    assert not reply.needs_finalize(current)  # 0.6 s since the last new word.
    current = feed(reply, current, [LOUD] * 25)
    assert reply.needs_finalize(current)
