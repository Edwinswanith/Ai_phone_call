"""Execute the approved plan using the existing signed, local media simulator."""

from __future__ import annotations

import asyncio
import json
import time
from contextlib import aclosing
from copy import deepcopy
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from urllib.parse import urlencode

import numpy as np
from pipecat.audio.g711 import pcm_to_ulaw, ulaw_to_pcm
from pipecat.processors.aggregators.llm_context import LLMContext
from websockets.asyncio.client import connect

from app.config import DEEPGRAM_INDIA_WS
from app.voice.deepgram_speech import FluxSpeech
from app.voice.history import prepare_caller_turn, remember_playback
from app.voice.prompts import system_instruction
from app.voice.performance import VoicePerformance
from app.voice.pipeline import build_gemini
from app.voice.session import Conversation, ConversationRequest
from benchmarks.voice_baseline.simulator.fixtures import FRAME, RATE, fixture_key, read_wav, verify, write_wav
from benchmarks.voice_baseline.simulator.planning import Budget, LimitReached, Meter, cost, snapshot
from benchmarks.voice_baseline.simulator.runner import SIM_NUMBER, execute, save_media
from benchmarks.voice_baseline.simulator.scoring import case_result, recognition, statistics_ms
from benchmarks.voice_lab.corpus import FIXTURES
from benchmarks.voice_lab.diagnostics import speech_recognition
from benchmarks.voice_lab.engines import save_played_stereo
from benchmarks.voice_lab.lab import read_catalog, run_lock, save_json, timestamp
from benchmarks.voice_lab.simulator import OPENING_GUARD_SECONDS, schedule, wait_progress
from .evidence import digest, read_json
from .local import PROJECT
from .plan import STT_CASE, TTS_MARKER, TTS_SENTENCE
from .trace import AuditPeer, Trace, capture, flux_wire, generated_event, generation_content


async def timed_historical(case, peer, call, path, _manifest, seconds):
    """Play the archive's caller track at its native pace after consent confirmation."""
    hard = time.monotonic() + seconds - 1

    def progress():
        return peer.delivered, peer.play_progress, len(peer.checkpoints)

    if not await wait_progress(lambda: call.consent == "granted" and call.consent_prompt_played,
                               progress, call.stop, hard, 28):
        return "opening_unconfirmed"
    await asyncio.sleep(OPENING_GUARD_SECONDS)
    pcm = read_wav(path / "caller_only.wav")
    seconds_of_audio = len(pcm) / (2 * RATE)
    if time.monotonic() + seconds_of_audio + 7 >= hard:
        return "insufficient_fixture_time"
    frames = (len(pcm) // 2 + FRAME - 1) // FRAME
    start = peer.delivered
    at = peer.enqueue_speech(pcm)
    peer.log("timed_fixture_start", fixture="authorized-caller-only", first_sample_ms=at, planned_frames=frames,
             first_offset_source="decoded MP3 track, not original packet timestamps")
    done = await wait_progress(lambda: peer.delivered >= start + frames, progress, call.stop, hard, 3)
    peer.log("fixture_delivery", fixture="authorized-caller-only", sent_frames=peer.delivered - start, planned_frames=frames)
    if not done:
        return "fixture_incomplete"
    # Allow the final endpoint and any answer to finish. Recorded quiet periods
    # remain part of the fixture, so only the transport is held here.
    await asyncio.sleep(3.5)
    tail = call.performance.active
    if tail and not await wait_progress(lambda: tail.outcome != "active", progress, call.stop, hard, 16):
        return "last_reply_unconfirmed"
    return "completed" if not call.stop.is_set() else "pipeline_stopped"


def synthetic_session():
    # Public scripted texts have no real participant or recording decision.
    return Conversation(ConversationRequest(to=SIM_NUMBER), 60, False, True, consent="granted")


def context_control(utterance: str, condition: str, *, opening_context: bool = False):
    request = ConversationRequest(to=SIM_NUMBER)
    call = synthetic_session()
    history = LLMContext()
    if condition != "first_request_after_app_opening":
        history.add_message({"role": "user", "content": "What did we start this call for?"})
        old = call.performance.begin()
        old.user_message_id = id(history.get_messages()[-1])
        if condition == "after_confirmed_reply":
            old.finish("completed")
            remember_playback(history, old.user_message_id, "We started this call to see how I can help.")
        else:
            old.finish("cancelled", "interrupted")
    history.add_message({"role": "user", "content": utterance})
    latest = history.get_messages()[-1]
    # Only the facts the current app actually sends are present. Prior opening audio
    # is not inserted into history. These controls hold operator defaults constant.
    call.request = request
    call.record_audio = True
    call.recording_mode = "prior_consent"
    call.recording_status = "recording"
    call.transcript_status = "live"
    call.consent_prompt_played = True
    call.opening_playback = "confirmed"  # The opening is a fixed precondition of all three controls.
    call.performance.begin().user_message_id = id(latest)
    return call, prepare_caller_turn(call, history, latest, opening_context=opening_context)


async def text_invocation(service, context, *, single_attempt: bool = False):
    from google.genai.types import GenerateContentConfig, HttpOptions, HttpRetryOptions

    invocation = await service.get_llm_adapter().get_llm_invocation_params(
        context, system_instruction=service._settings.system_instruction,
        ensure_last_message_is_user=service._should_inject_trailing_user_message(),
    )
    config = GenerateContentConfig(**service._build_generation_params(
        system_instruction=invocation["system_instruction"], tools=[], tool_config=None,
    ))
    if single_attempt:
        config.http_options = HttpOptions(retry_options=HttpRetryOptions(attempts=1))
    messages = invocation["messages"]
    content = generation_content(messages, config.system_instruction)
    token_bound = len(config.system_instruction.encode("utf-8")) + 256 + sum(
        24 + len(part["text"].encode("utf-8")) for row in content["messages"] for part in row["parts"]
    )
    return messages, config, content, token_bound


def text_request_digest(content: dict) -> str:
    return sha256(json.dumps(content, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


async def llm_controls(settings, plan, meter, trace, *, context_builder=None, collected=None):
    rows = [] if collected is None else collected
    trace.bind(synthetic_session())
    for index, (name, condition, repeat) in enumerate(plan["text_conditions"], start=1):
        if context_builder:
            call, context = context_builder(name)
        else:
            call, context = context_control(plan["text_cases"][name], condition,
                                            opening_context=settings.cascade_opening_context_enabled)
        service = build_gemini(settings, call)
        client = service._client
        try:
            messages, configuration, content, token_bound = await text_invocation(
                service, context, single_attempt=bool(plan.get("text_only")),
            )
            if "input_byte_bounds" in plan and token_bound != plan["input_byte_bounds"][name]:
                raise ValueError("The text request differs in size from the approved plan.")
            if "request_digests" in plan and text_request_digest(content) != plan["request_digests"][name]:
                raise ValueError("The rendered text request does not match the approved plan.")
            meter.gemini(token_bound)
            trace.event("gemini.request", turn_id=index, condition=condition, case=name, repetition=repeat,
                        model=settings.gemini_model, temperature=configuration.temperature,
                        max_output_tokens=configuration.max_output_tokens, content=content)
            began = time.monotonic()
            text = []
            cold = None
            used = None
            served = None
            complete = False
            try:
                async with asyncio.timeout(settings.provider_timeout_seconds * 1.5):
                    async with aclosing(await client.aio.models.generate_content_stream(
                        model=settings.gemini_model, contents=messages, config=configuration,
                    )) as responses:
                        async for chunk in responses:
                            fields, result = generated_event(chunk)
                            trace.event("gemini.delta", turn_id=index, content=result, **fields)
                            served = fields["served_model"] or served
                            used = fields["usage"] or used
                            for candidate in result["candidates"]:
                                for delta in candidate["parts"]:
                                    if delta and cold is None:
                                        cold = (time.monotonic() - began) * 1000
                                    text.append(delta)
                complete = True
            except TimeoutError:
                trace.event("gemini.timeout", turn_id=index)
            finally:
                trace.event("gemini.stream_end", turn_id=index, consumed_to_end=complete)
            billed = {"gemini_input_token": (used or {}).get("input", token_bound),
                      "gemini_output_token": (used or {}).get("output", meter.output_limit)
                      + (used or {}).get("thinking", 0)}
            if not complete:
                billed["gemini_output_token"] = max(meter.output_limit, billed["gemini_output_token"])
            rows.append({"case": name, "condition": condition, "repeat": repeat, "turn_id": index,
                         "served_model": served, "request": content, "generated": "".join(text),
                         "first_token_ms": cold, "complete": complete, "usage": billed, "estimate_usd": str(cost(billed))})
            if plan.get("project_opening_control") and complete:
                from .controlled_output import project_tts

                projection = await project_tts(call, text)
                rows[-1]["projected_tts"] = projection
                trace.event("text.projected_tts", turn_id=index, content=projection)
        finally:
            await client.aio.aclose()
    return rows


async def stt_controls(settings, meter, trace):
    meter.charge(stt_minute=meter.limits["stt_minute"])
    trace.bind(synthetic_session())
    case = next(row for row in read_catalog() if row["id"] == STT_CASE)
    clips = [read_wav(FIXTURES / (fixture_key(STT_CASE, index) + ".wav")) for index in (1, 2, 4)]
    reference = " ".join(case["turns"][index]["text"] for index in (1, 2, 4))
    pcm = ulaw_to_pcm(pcm_to_ulaw(bytes(RATE) + bytes(RATE).join(clips) + bytes(RATE * 2)))
    rows = []
    for profile in (settings.stt_default_profile, "indian_english"):
        text, languages, interim, final = await speech_recognition(settings, {"recognition_profile": profile}, pcm)
        result = {"profile": profile, "reference": reference, "stt": text, "languages": languages,
                  "interim_ms": interim, "final_ms": final, **recognition(reference, text)}
        trace.event("isolated_stt.result", profile=profile, content=result)
        rows.append(result)
    return rows


async def collect_audio(stream, *, interrupt: bool = False):
    started = time.monotonic()
    first, chunks = None, bytearray()
    async with aclosing(stream) as audio:
        async for packet in audio:
            if first is None:
                first = (time.monotonic() - started) * 1000
            chunks.extend(packet)
            if interrupt:
                break
    return bytes(chunks), first


async def tts_controls(settings, meter, trace, directory: Path):
    trace.bind(synthetic_session())
    voice = settings.deepgram_tts_english_model
    rows = []

    def save(tag, text, pcm, first, *, cancelled=False):
        if len(pcm) < 2 or len(pcm) % 2:
            raise ValueError("Flux returned missing or unaligned PCM audio.")
        filename = tag + ".wav"
        write_wav(directory / filename, pcm)
        rows.append({"variant": tag, "input": text, "first_audio_ms": first, "pcm_seconds": len(pcm) / (2 * RATE),
                     "recording": filename, "cancelled": cancelled})

    async def from_adapter(speech, name, text, interrupt=False):
        meter.charge(tts_character=len(text))
        pcm, first = await collect_audio(speech.stream(voice, text), interrupt=interrupt)
        save(name, text, pcm, first, cancelled=interrupt)

    async def direct(socket, tag, fragments):
        text = "".join(fragments)
        meter.charge(tts_character=len(text))
        started = time.monotonic()
        for fragment in fragments:
            await socket.send(json.dumps({"type": "Speak", "text": fragment}))
        await socket.send('{"type":"Flush"}')
        chunks, first = bytearray(), None
        async with asyncio.timeout(settings.provider_timeout_seconds * 2):
            while True:
                packet = await socket.recv()
                if isinstance(packet, bytes):
                    if first is None:
                        first = (time.monotonic() - started) * 1000
                    chunks.extend(packet)
                else:
                    event = json.loads(packet)
                    trace.event("tts.direct_event", variant=tag, message_type=event.get("type"),
                                code=event.get("code"))
                    if event.get("type") == "Error":
                        raise RuntimeError("Flux direct test returned an error.")
                    if event.get("type") == "SpeechMetadata":
                        break
        save(tag, text, bytes(chunks), first)

    with flux_wire(trace):
        async with FluxSpeech(settings) as speech:
            await from_adapter(speech, "adapter-cold-opening-marker", TTS_MARKER)
            await from_adapter(speech, "adapter-warm-target", TTS_SENTENCE)
            await from_adapter(speech, "adapter-interruption-one", TTS_SENTENCE, True)
            await from_adapter(speech, "adapter-interruption-two", TTS_SENTENCE, True)
            await from_adapter(speech, "adapter-fresh-after-cancel", TTS_SENTENCE)
    params = urlencode({"model": voice, "encoding": "linear16", "sample_rate": RATE, "mip_opt_out": "true"})
    async with connect(f"{DEEPGRAM_INDIA_WS}/v2/speak?{params}", open_timeout=settings.provider_timeout_seconds,
                       close_timeout=1, additional_headers={"Authorization": "Token " + settings.deepgram_api_key.get_secret_value()}) as socket:
        await direct(socket, "direct-cold-target", [TTS_SENTENCE])
        before, after = TTS_SENTENCE.split("after ", 1)
        await direct(socket, "direct-warm-two-chunks", [before, "after " + after])
    return rows


def record_usage(evidence):
    counts = {"stt_minute": evidence.stt_samples / RATE / 60, "tts_character": evidence.synthesized_chars,
              "gemini_input_token": 0, "gemini_output_token": 0}
    for item in evidence.all_requests():
        reported = item["usage"]
        if item["finished"] and reported:
            counts["gemini_input_token"] += reported["input"]
            counts["gemini_output_token"] += reported["output"]
        else:
            counts["gemini_input_token"] += max(reported.get("input", 0), item["input_byte_proxy"])
            counts["gemini_output_token"] += max(reported.get("output", 0), evidence.meter.output_limit)
    return counts


async def e2e(settings, phase, directory, trace, meter, baseline, *, paid=True, fixture_pack: Path | None = None):
    name = phase["id"]
    isolated_media = phase["kind"] == "historical"
    if isolated_media:
        library = baseline / "historical"
        sample = library / "caller_only.wav"
        expected = read_json(baseline / "evidence.json")["historical"]["audio"]["caller_only.wav"]["sha256"]
        if digest(sample) != expected:
            raise ValueError("The authorized caller fixture differs from the approved copy.")
        case = {"id": name, "language": "en", "recording_mode": "prior_consent",
                "limit_seconds": phase["seconds"], "turns": []}
        driver, manifest = timed_historical, {}
    else:
        library = FIXTURES if fixture_pack is None else fixture_pack
        case = deepcopy(next(row for row in read_catalog() if row["id"] == name) if fixture_pack is None else phase["scenario"])
        case["limit_seconds"] = phase["seconds"]
        manifest = verify([case], library)
        if case.get("adaptive_interview"):
            from benchmarks.voice_lab.sana_adaptive import schedule_adaptive_interview

            driver = schedule_adaptive_interview
        elif case.get("interview"):
            from benchmarks.voice_lab.sana import schedule_interview

            driver = schedule_interview
        else:
            driver = schedule
    meter.charge(stt_minute=meter.limits["stt_minute"])
    scratch = directory / "scratch"
    scratch.mkdir()
    interview_opening = bool(case.get("first_question_only"))

    def capture_session(evidence):
        evidence.allow_first_token_retry = bool(phase.get("allow_sana_first_token_retry"))
        return capture(trace, evidence, use_provider_meter=paid, interview_opening=interview_opening)

    call, peer, evidence, manager, outcome = await execute(
        settings, case, phase.get("network", "normal"), phase.get("seed", 4107), phase["seconds"], scratch, library, manifest, meter,
        hook=capture_session,
        peer_type=AuditPeer, scheduler=driver,
    )
    if (case.get("adaptive_interview")
            and call.disconnect_reason in {"interview_target_reached", "interview_candidate_finished"}
            and any(row["speaker"] == "assistant" and row["state"] == "played" and
                    any(closing in row["text"].lower() for closing in
                        ("reached the end of the screening", "that concludes the screening")) for row in call.transcript)):
        outcome = "completed"
    result = case_result(case, call, peer, evidence, outcome) if not isolated_media else {
        "id": name, "outcome": outcome, "status": "exploratory", "critical": [],
        "recognition_reference": None, "performance": call.performance.public(),
        "stale_playback_count": peer.stale_after_clear, "call_error": call.error, "diagnostics": call.diagnostics,
        "timeline": peer.events,
    }
    usage = record_usage(evidence)
    result.update(usage=usage, estimated_cost_usd=float(cost(usage)), runtime_ms=peer.ms(), recording_consent=call.consent,
                  budget_stop=evidence.stop_reason, simulator_audio_stops=peer.clear_times, media_drops=peer.network_drops,
                  fixture_deliveries=[row for row in peer.events if row["event"] == "fixture_delivery"],
                  confirmed=[row for row in call.transcript if row["speaker"] == "assistant"],
                  user_segments=[row for row in call.transcript if row["speaker"] == "customer"])
    if call.interview:
        result["interview"] = call.interview.public(retained=call.can_retain_transcript)
        result["interview_report"] = call.interview_report
        if case.get("resume_ingestion"):
            from benchmarks.voice_lab.sana_resume_fixtures import review_resume_requests

            context_review = review_resume_requests(result["gemini_requests"], call.interview.application)
            result["resume_ingestion"] = case["resume_ingestion"] | {"provider_request_review": context_review}
            if not interview_opening and context_review["status"] != "pass":
                result["status"] = "fail"
                result["investigation"].append({"stage": "resume context", "evidence": context_review})
        if case.get("contact_ingestion"):
            result["contact_ingestion"] = case["contact_ingestion"]
    if case.get("adaptive_interview"):
        result["opening_playback_confirmed"] = call.diagnostics.get("sana_permission_playback_confirmed", 0)
        result["turn_selection"] = [row for row in peer.events if row["event"] == "fixture_start"]
        result["target_duration_seconds"] = call.interview.target_seconds
        result["hard_duration_seconds"] = call.max_seconds
    if call.can_retain_transcript:
        artifacts = save_media(manager, call, peer, directory / "recording", directory / "transcript.json")
        if played := save_played_stereo(manager.settings, peer, directory / "simulator-playback"):
            artifacts["simulator_stereo"] = played
        result["artifacts"] = {key: Path(path).relative_to(directory).as_posix() for key, path in artifacts.items()}
        if original := manager.store.file(call.id, "transcript.txt"):
            (directory / "transcript.txt").write_bytes(original.read_bytes())
        if case.get("adaptive_interview") and (original := manager.store.file(call.id, "metadata.json")):
            from .local import write_json

            metadata = read_json(original)
            for field in ("recipient", "to"):
                metadata.pop(field, None)
            write_json(directory / "metadata.json", metadata, exclusive=True)
    if peer.stale_after_clear and "stale playback" not in result["critical"]:
        result["critical"].append("stale playback")
    if interview_opening:
        from benchmarks.voice_lab.sana_adaptive import review_first_question

        review = review_first_question(case, call, peer, trace.events)
        result["opening_review"] = review
        result["complete"] = result["complete"] and all(review["checks"].values())
        result["status"] = "pass" if result["complete"] else "fail"
    if case.get("participation_recovery_probe"):
        retries = [row for row in result["turn_selection"]
                   if row["reply_label"] == "availability-clarification" and row["choice"] == "confirmed_gate_clarification"]
        observed = result["latency_samples_ms"].get("interruption_to_simulated_stop", [])
        checks = {"unclear_reply_clarified": call.diagnostics.get("sana_availability_unclear") == 1,
                  "distinct_reply_delivered": len(retries) == 1 and any(
                      row["fixture"] == retries[0]["fixture"] and row["sent_frames"] == row["planned_frames"]
                      for row in result["fixture_deliveries"]
                  ),
                  "participation_confirmed": call.interview.agreement == "agreed",
                  "recording_separately_authorized": call.consent_prompt_played and call.consent == "granted",
                  "both_buffered_interruptions_observed": len(observed) == 2,
                  "both_stops_within_250_ms": len(observed) == 2 and all(value < 250 for value in observed)}
        result["participation_recovery_review"] = checks
        result["status"] = "pass" if result["complete"] and all(checks.values()) else "fail"
    return result


async def run(settings, plan, approved: Decimal, directory: Path, baseline: Path):
    config = snapshot(settings, PROJECT)
    if config["source_sha256"] != plan["settings"] or config["gemini"] != plan["model_parameters"]:
        raise ValueError("The effective production baseline changed. This approved plan cannot run.")
    candidate = bool(plan.get("cascade_opening_context_enabled"))
    if settings.cascade_opening_context_enabled:
        raise ValueError("The opening-context setting must remain off outside the audit process.")
    if candidate:
        settings = settings.model_copy(update={"cascade_opening_context_enabled": True})
        config["default_system_instructions"] = {
            lang: system_instruction(ConversationRequest(to=SIM_NUMBER, language=lang), opening_context=True)
            for lang in ("en", "ta", "mixed")
        }
    config["cascade_opening_context_enabled"] = candidate
    for name, hash_ in plan["input_fixtures"].items():
        if name == "authorized-caller-only":
            path = baseline / "historical" / "caller_only.wav"
        else:
            path = FIXTURES / f"{name}.wav"
        if digest(path) != hash_:
            raise ValueError("A pinned fixture changed. This approved plan cannot run.")
    budget = Budget(approved)
    state = {"status": "running", "plan": plan["id"], "started_ist": timestamp(),
             "reserved_usd": "0", "phases": [], "approved_estimated_cap_usd": str(approved)}
    save_json(directory / "configuration.json", config)
    save_json(directory / "plan.json", plan)
    status = directory / "status.json"
    start = time.monotonic()
    with run_lock():
        for phase in plan["phases"]:
            remaining = plan["maximum_runtime_seconds"] - (time.monotonic() - start)
            if remaining <= 0 or budget.stopped or (directory / "stop").exists():
                state["status"] = "stopped"
                break
            kind = phase["kind"]
            folder = directory / phase["id"]
            folder.mkdir()
            trace = Trace()
            meter = Meter(budget, phase["limits"], phase["request_limit"], 2 * settings.gemini_max_output_tokens)
            state["active"] = phase["id"]
            save_json(status, state)
            print("Audit phase:", phase["id"], flush=True)
            try:
                async with asyncio.timeout(min(remaining, phase["seconds"] + 18)):
                    if kind in {"conversation", "historical"}:
                        detail = await e2e(settings, phase, folder, trace, meter, baseline)
                    elif kind == "llm":
                        detail = {"rows": await llm_controls(settings, plan, meter, trace)}
                    elif kind == "stt":
                        detail = {"rows": await stt_controls(settings, meter, trace)}
                    else:
                        detail = {"rows": await tts_controls(settings, meter, trace, folder)}
                detail.update(status=detail.get("status", "completed"), trace_truncated=trace.truncated)
            except Exception as exc:
                detail = {"status": "failed", "error_type": type(exc).__name__, "trace_truncated": trace.truncated}
                if isinstance(exc, LimitReached):
                    detail["budget_stop"] = str(exc)
            finally:
                trace.write(folder)
            detail["reserved_usage"] = meter.reservations
            save_json(folder / "metrics.json", detail)
            state["phases"].append({"id": phase["id"], "status": detail["status"],
                                    "error": detail.get("error_type"), "outcome": detail.get("outcome")})
            state["reserved_usd"] = str(budget.reserved)
            save_json(status, state)
            if detail.get("critical") or detail.get("budget_stop") or budget.stopped:
                state["status"] = "stopped"
                state["reason"] = detail.get("budget_stop") or detail.get("critical")
                break
    state["active"] = None
    state["finished_ist"] = timestamp()
    if state["status"] == "running":
        state["status"] = "finished_with_failures" if any(x["status"] == "failed" for x in state["phases"]) else "finished"
    save_json(status, state)
    return state
