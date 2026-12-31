"""Words that recognition sent too late, or that the caller said while Mira prepared an answer. From the calls of 30 and 31 December 2026."""

import asyncio

import pytest

from app.voice.mira_providers import RecognitionResult, RecognitionWord
from test_mira_constant_noise import detector, finished, on, spoken  # noqa: F401
from test_mira_phone import phone  # noqa: F401
from test_mira_relisten import answer, heard_turns, utterance
from test_mira_whole_calls import tell

ASK = "I'm sorry to hear that. Since when?"


async def late(line, text, start, end, confidence=.95):
    """Recognition sends these words now. They were spoken at `start` to `end`, in seconds of the call."""
    spans = tuple(RecognitionWord(word, confidence, start, end) for word in text.split())
    await line.voice.stt.receive(RecognitionResult(start, end + .2, text, confidence, True, False, end, spans, start, line.voice.stt.generation))


async def turn_of_kishore(line, text="Like, I have a", confidence=.95):
    """The turn ends at `end` with a last written word half a second before it, and Mira is speaking."""
    from app.voice.mira_voice import Utterance

    voice = line.voice
    await line.play(1, False)
    onset = voice.timeline.cursor
    await line.play(2, False)
    end = voice.timeline.cursor / 8000
    current = Utterance(voice.capture_id + 1, audio_onset=onset, audio_start=onset / 8000, audio_tail=end, final_coverage=end, generation=voice.playback_id)
    from time import perf_counter
    current.ends_at = current.final_at = perf_counter() - 3
    current.finals = {onset: (1, text, confidence)}
    current.words = {onset: tuple(RecognitionWord(word, confidence) for word in text.split())}
    current.spans = {onset: end - .8}
    voice.input = current
    await voice._settle(current)
    await line.play(1, False)
    return end


def kept(line):
    return [event["text"] for event in line.events if event["event"] == "recognition_diagnostic" and event["decision"] == "kept"]


async def next_turn(line, text, again=()):
    finished(line)
    return await utterance(line, text, .95, again)


def test_the_last_word_that_came_four_seconds_late_joins_the_next_sentence(phone):  # noqa: F811
    async def scenario(line):
        end = await turn_of_kishore(line)
        await late(line, "pain.", end - .5, end - .1)
        assert kept(line) == ["pain."]
        turn = await next_turn(line, "In my knee.")
        assert turn["heard"] == turn["planned"] == "pain. In my knee."
        assert (await next_turn(line, "Since Monday."))["heard"] == "Since Monday."  # Used once.

    on(phone, scenario, tell(ASK), tell(ASK), tell(ASK))


def test_words_that_were_already_written_are_not_added_twice(phone):  # noqa: F811
    async def scenario(line):
        end = await turn_of_kishore(line, "I have knee pain.")
        await late(line, "I have knee pain.", end - 2, end - .8)
        assert not kept(line)
        await late(line, "knee pain", end - .5, end - .1)
        assert (await next_turn(line, "I said knee pain."))["heard"] == "I said knee pain."

    on(phone, scenario, tell(ASK), tell(ASK))


@pytest.mark.parametrize("text, confidence", [("pain", .4), ("Yes.", .99), ("Hello?", .99), ("So", .99), ("One moment, please.", .99),
                                              ("sorry to hear that", .99)])
def test_guesses_small_words_and_miras_own_voice_are_not_kept(phone, text, confidence):  # noqa: F811
    async def scenario(line):
        end = await turn_of_kishore(line)
        await late(line, text, end - .5, end - .1, confidence)
        assert not kept(line)

    on(phone, scenario, tell(ASK))


def test_words_spoken_after_mira_began_are_not_kept(phone):  # noqa: F811
    async def scenario(line):
        end = await turn_of_kishore(line)
        await line.play(2, False)
        await late(line, "the television news", end + .5, end + 1)
        assert not kept(line)

    on(phone, scenario, tell(ASK))


def test_a_question_asked_while_she_prepared_is_answered_without_asking_again(phone):  # noqa: F811
    question = "Can you recommend me some medications on that?"

    async def scenario(line):
        end = await turn_of_kishore(line, "My headache is very severe.")
        await late(line, question, end - .4, end - .1)
        finished(line)
        line.voice.empty_wait = .05
        await line.voice._answer_late()
        await asyncio.sleep(.3)
        assert heard_turns(line)[-1]["heard"] == question and len(spoken(line)) == 2

    on(phone, scenario, tell(ASK), tell("The doctor can tell you that."))


def test_a_single_late_word_does_not_make_her_speak_again(phone):  # noqa: F811
    async def scenario(line):
        end = await turn_of_kishore(line)
        await late(line, "pain.", end - .5, end - .1)
        finished(line)
        await line.voice._answer_late()
        assert line.voice.input is None and len(spoken(line)) == 1 and line.voice.late_words

    on(phone, scenario, tell(ASK))


def test_late_words_never_reach_a_booking_question(phone):  # noqa: F811
    async def scenario(line):
        voice, end = line.voice, await turn_of_kishore(line)
        await late(line, "yes please book that", end - .5, end - .1)
        assert voice.late_words
        assert voice._take_late("What?", {"operation": "book"}) == "" and voice.late_words is None

    on(phone, scenario, tell(ASK))


def test_late_words_wait_until_the_name_is_given(phone):  # noqa: F811
    async def scenario(line):
        end = await turn_of_kishore(line)
        await late(line, "pain.", end - .5, end - .1)
        line.talk.engine.awaiting = "name"
        assert line.voice._take_late("Kishore.", None) == "" and line.voice.late_words
        line.talk.engine.awaiting = None
        assert line.voice._take_late("Tomorrow.", None) == "pain."

    on(phone, scenario, tell(ASK))


def test_old_words_are_forgotten(phone):  # noqa: F811
    async def scenario(line):
        end = await turn_of_kishore(line)
        await late(line, "pain.", end - .5, end - .1)
        line.voice.timeline.cursor += 31 * 8000
        assert line.voice._take_late("Tomorrow.", None) == ""

    on(phone, scenario, tell(ASK))


def test_an_unfinished_sentence_with_more_sound_is_listened_to_again(phone):  # noqa: F811
    async def scenario(line):
        line.again.append(answer("Like, I have a knee pain."))
        end = await turn_of_kishore(line)
        turn = heard_turns(line)[-1]
        assert turn["heard"] == "Like, I have a knee pain." and turn["heard_first"] == "Like, I have a" and len(line.clips) == 1
        await late(line, "knee pain.", end - .5, end - .1)
        assert not kept(line)  # The second listening already has them.

    on(phone, scenario, tell(ASK))


@pytest.mark.parametrize("again", [None, answer("Like, I have a"), answer("Like, I have a cake now", .3)])
def test_a_second_listening_without_more_words_changes_nothing(phone, again):  # noqa: F811
    async def scenario(line):
        line.again.append(again)
        await turn_of_kishore(line)
        assert heard_turns(line)[-1]["heard"] == "Like, I have a" and len(line.clips) == 1

    on(phone, scenario, tell(ASK))


def test_a_finished_sentence_is_not_listened_to_again(phone):  # noqa: F811
    async def scenario(line):
        await turn_of_kishore(line, "I have knee pain.")
        assert not line.clips

    on(phone, scenario, tell(ASK))


async def play_to_the_end(line):
    from app.voice.mira_voice import VoiceEvent

    for event in ("playback_started", "playback_voiced", "playback_finished"):
        await line.voice.on_playback(VoiceEvent(event=event, playback_id=line.voice.playback.id))


def test_when_her_sentence_ends_the_waiting_question_is_answered(phone):  # noqa: F811
    async def scenario(line):
        end = await turn_of_kishore(line, "My headache is very severe.")
        await late(line, "Can you recommend me some medications?", end - .4, end - .1)
        line.voice.empty_wait = .05
        await play_to_the_end(line)
        await asyncio.sleep(.3)
        assert heard_turns(line)[-1]["heard"] == "Can you recommend me some medications?" and len(spoken(line)) == 2

    on(phone, scenario, tell(ASK), tell("The doctor can tell you that."))


def test_a_late_yes_books_nothing(phone):  # noqa: F811
    from test_mira_relisten import SLOT, waiting_for_name

    async def scenario(line):
        waiting_for_name(line)
        await utterance(line, "My name is Kishore.", .95)
        engine, voice = line.talk.engine, line.voice
        assert engine.snapshot()["pending"]  # "For Kishore, shall I book ...?"
        at = voice.timeline.cursor / 8000
        voice.late_from, voice.late_until = 0, voice.timeline.cursor
        voice.late_words = {voice.timeline.cursor - 100: ("yes book that please", .99)}
        turn = await utterance(line, "What time is that?", .95)
        assert turn["planned"] == "What time is that?" and "commit" not in str(turn["tools"]) and voice.late_words is None and at and SLOT
        assert not any(event.get("result") for event in line.events if event["event"] == "speak")

    on(phone, scenario, tell("It is at eleven thirty."))
