"""Replay Gemini text through the cascade sentence boundary without billing TTS."""

from time import monotonic, perf_counter_ns

from pipecat.utils.text.simple_text_aggregator import SimpleTextAggregator
from pipecat.utils.text.transforms import strip_markdown

from app.voice.deepgram_speech import render_speech
from app.voice.interview import safe_interview_reply
from app.voice.interview_reply import InterviewReply
from app.voice.opening_guard import OpeningGuard, identity_prefix
from app.voice.prompts import recovery_prompt


async def project_tts(call, deltas: list[str]) -> dict:
    turn = call.performance.active
    guard = None
    if turn and turn.guard_repeated_opening and call.opening_playback == "confirmed":
        if prefix := identity_prefix(call.request, interview=call.interview is not None):
            guard = OpeningGuard(prefix, keep_greeting=turn.keep_opening_greeting)
    aggregator = SimpleTextAggregator()
    interview_reply = (InterviewReply(turn.recruitment_scope, turn.recruitment_process_reply)
                       if call.interview and turn else None)
    requests, spoken, timings = [], [], []
    changes = 0
    recruiting_changes = 0

    async def submit(segment):
        nonlocal changes, recruiting_changes
        text = segment.text
        if guard:
            began = perf_counter_ns()
            text = guard.apply(text)
            timings.append(perf_counter_ns() - began)
            changes += int(text != segment.text)
        if call.interview and text.strip():
            options = ({"discussing_recruitment": turn.discussing_recruitment,
                        "process_reply": turn.recruitment_process_reply} if turn else {})
            safe = safe_interview_reply(text, **options)
            recruiting_changes += int(safe != text)
            text = safe
            if turn and not turn.asked_to_repeat:
                interview = call.interview
                text = interview.redirect_early_invitation(text, interview.elapsed(monotonic(), call.started_monotonic))
                text = interview.avoid_repeated_question(text)
        if text.strip():
            prepared = await strip_markdown(text.lstrip("\n"), segment.type)
            if prepared.strip():
                spoken.append(prepared.strip())
                requests.append(render_speech(prepared))

    async def aggregate(delta):
        async for segment in aggregator.aggregate(delta):
            await submit(segment)

    for delta in deltas:
        if text := interview_reply.feed(delta) if interview_reply else delta:
            await aggregate(text)
    if interview_reply and (tail := interview_reply.flush()):
        await aggregate(tail)
    if tail := await aggregator.flush():
        await submit(tail)
    needs_recovery = bool(guard and guard.needs_recovery)
    if needs_recovery:
        recovery = recovery_prompt(call.request.language)
        spoken.append(recovery)
        requests.append(render_speech(recovery))
    return {"text": " ".join(spoken), "flux_speak_texts": requests,
            "interview_route": interview_reply.route if interview_reply else None,
            "guard_changes": changes, "recruiting_guard_changes": recruiting_changes,
            "guard_processing_ns": timings, "needs_recovery": needs_recovery}
