"""Replay the same synthetic telephone calls through two versions of Mira, offline, and compare them.

    python -m benchmarks.mira_natural.run --baseline <folder with app/ and tests/, or a git revision>   compare decisions, words and requests
    python -m benchmarks.mira_natural.run --baseline HEAD --latency 100                                  alternating timed pairs
    python -m benchmarks.mira_natural.run --baseline HEAD --sheet sheet.md                              a blinded style sheet, with its key beside it
    python -m benchmarks.mira_natural.run --baseline HEAD --real-model                                  prints the cost only. Add --run-approved to spend it

The model, recognition and voice are scripted, and connections outside this computer are refused. So the first three prove decisions, wording by
the application, request counts and code time. They prove nothing about how the real model answers or how the real voice sounds. The
last one sends these invented calls to the real Gemini, for both versions. It never places a call and never opens a real database.
"""

import argparse
import asyncio
import json
import os
import random
import re
import statistics
import subprocess
import sys
import tarfile
import tempfile
from io import BytesIO
from pathlib import Path
from time import perf_counter

BACKEND = Path(__file__).resolve().parents[2]
RUPEES_PER_REQUEST = .85  # At Google's published price in December 2026, for the longest prompt that was tried.


# ------------------------------------------------------------ One version, in its own process

def refuse_the_network() -> None:
    """Block both ways out: a plain connection, and the name lookup that every asynchronous client needs first."""
    import socket
    connect, lookup, here = socket.socket.connect, socket.getaddrinfo, {"127.0.0.1", "::1", "localhost"}

    def local_connect(self, address):
        if isinstance(address, tuple) and address[0] not in here:
            raise OSError("This evaluation is offline.")
        return connect(self, address)

    def local_lookup(host, *args, **options):
        if host not in here:
            raise OSError("This evaluation is offline.")
        return lookup(host, *args, **options)
    socket.socket.connect, socket.getaddrinfo = local_connect, local_lookup


class Call:
    """One call through the real engine, voice session and Plivo media code of this version."""

    def __init__(self, tools, name):
        from cases import CASES, EDGES, REPAIRS
        self.t, self.name = tools, name
        self.script, self.setup, self.check = (CASES | REPAIRS | EDGES)[name]
        self.turns, self.model_input, self.proposed, self.heard, self.told = [], [], [], [], []

    async def generate(self, contents, config):
        self.requests += 1
        self.asked_at = self.asked_at or perf_counter()
        self.heard.append(contents[-1].parts[0].text)
        self.told.append(config.system_instruction.partition("Right now: ")[2])
        self.model_input.append(len(config.system_instruction) + sum(len(part.text or "") for content in contents for part in content.parts or []))
        if self.setup.get("slow"):
            await asyncio.sleep(.03)
        if real := self.t.get("real"):
            answer = await real(contents, config)
            self.proposed += [{"name": part.function_call.name, "args": dict(part.function_call.args or {}), "scripted": False}
                              for part in answer.candidates[0].content.parts or [] if part.function_call]
            return answer
        plan = self.plan or ("reply", {"text": "Could you tell me a little more?", "offered_slot_ids": []})
        if plan[0] == "malformed":
            from google.genai import types
            return types.GenerateContentResponse(candidates=[types.Candidate(finish_reason="MALFORMED_FUNCTION_CALL")])
        self.proposed.append({"name": plan[0], "args": plan[1], "scripted": self.plan is not None})
        return self.t["function_reply"](plan)

    generate.timings = {}

    async def run(self):
        t, call = self.t, self
        repo, docs = t["fresh"](known=self.setup.get("known", "Kisho Kumar"), visit=self.setup.get("visit"))
        reserved, _ = repo.reserve(t["CALL_ID"], t["CALLER"], 180)
        engine = t["PhoneGemini"](repo, reserved)
        engine.recognise()
        engine.slow_after = .005 if self.setup.get("slow") else 3.5
        engine.quick = engine.ask_when = engine.ask_reason = True
        self.plan, self.requests, self.synth, frames = None, 0, [], []

        async def generate(contents, config):
            return await call.generate(contents, config)
        generate.timings = {}
        engine.generate = generate
        operations = {"n": 0}
        atomic = repo._atomic

        def counted(**options):
            operations["n"] += 1
            return atomic(**options)
        repo._atomic = counted

        class Speech:
            async def stream(self, text):
                call.synth.append(text)
                if call.setup.get("voice_fails") and len(call.synth) == 1:
                    raise OSError("The voice did not answer.")
                yield b"\x70\x17" * 1600
                yield b"\x70\x17" * 1600

        class Wire:
            async def send_json(self, message):
                frames.append((perf_counter(), message))

        media = t["PhoneMedia"](Wire(), "stream-1")
        traces, prepared = [], []

        async def emit(message):
            if message["event"] == "turn_trace":
                traces.append(message)
            if message["event"] == "speak":
                prepared.append((perf_counter(), message))
            await media.emit(message)

        voice = t["PhoneVoice"](engine, emit, tts=t["speech"](call) if "speech" in t else Speech())
        voice.pre_turn = engine.identity_turn
        voice.silence_seconds, engine.on_slow = 600, voice._one_moment
        engine.last_reply = engine.opening(recorded=True)
        engine.known = engine.known if self.setup.get("known", 1) else None

        async def finish_playing():
            if voice.stream_task:
                await voice.stream_task
            if media.checkpoint:
                await media.receive(voice, {"event": "playedStream", "streamId": "stream-1", "name": media.checkpoint})

        for place, (text, plan, options) in enumerate(self.script):
            if options.get("gone"):
                t["take"](docs, options["gone"])
            self.plan, self.requests, self.asked_at = plan, 0, None
            frames.clear(), traces.clear(), prepared.clear(), self.synth.clear()
            before, tools = operations["n"], len(self.proposed)
            current = t["Utterance"](voice.turn_id + 1, generation=voice.playback_id)
            pending = engine.snapshot()["pending"]
            if pending and pending["acknowledged"] and not options.get("cut"):
                current.proposal = t["ProposalRef"](proposal_id=pending["id"], generation=pending["generation"])
            current.barged_in = bool(options.get("cut"))
            current.finals = {0: (1, text, .97)}
            current.words = {0: tuple(t["RecognitionWord"](word, .97) for word in text.split())}
            current.audio_tail = current.final_coverage = 1.0
            voice.input, voice.turn_id = current, voice.turn_id + 1
            started = perf_counter()
            current.ends_at = current.final_at = started - 3
            settling = asyncio.create_task(voice._settle(current))
            while (call.setup.get("slow") or t.get("real")) and not settling.done():  # "One moment, please" is played while the model works.
                await asyncio.sleep(.001 if call.setup.get("slow") else .01)
                if media.checkpoint:
                    await media.receive(voice, {"event": "playedStream", "streamId": "stream-1", "name": media.checkpoint})
            await settling
            spoken_at, spoken = prepared[-1]
            unheard = options.get("unheard") or place + 1 < len(self.script) and self.script[place + 1][2].get("cut")
            if voice.stream_task:
                await voice.stream_task
            first = next((at for at, message in frames if message["event"] == "playAudio" and at >= spoken_at), None)  # None for a handover, which Plivo speaks itself.
            if unheard:
                await media.emit({"event": "clear", "playback_id": voice.playback_id})
                voice.playback = None
            else:
                await finish_playing()
            voice._cancel_playback_timeout()
            voice._stop_waiting()
            raw = self.proposed[tools:]
            words = [row["args"].get("text", "") for row in raw]
            own = traces[-1]["reply"] if traces else spoken["text"]
            self.turns.append({
                "caller": text, "proposed": raw, "source": self.source(own, words, spoken, traces[-1]["intent"] if traces else spoken["intent"]),
                "intent": spoken["intent"], "feeling": getattr(engine, "feeling", ""), "controller": own, "spoken": spoken["text"], "pending": bool(spoken["pending"]),
                "requests": self.requests, "database": operations["n"] - before, "voice_starts": len(self.synth),
                "audio_messages": sum(message["event"] == "playAudio" for _, message in frames), "offered": [slot["id"] for slot in engine.state.slots],
                "model_request_ms": (self.asked_at - started) * 1000 if self.asked_at else None, "tools_ms": spoken["metrics"].get("tools_ms"),
                "decision_ms": (spoken_at - started) * 1000, "first_audio_ms": (first - started) * 1000 if first else None})
        await voice.stop()
        rows = docs.rows_by_name["appointments"]
        self.booked = [row["slot_id"] for row in rows if row["status"] == "confirmed" and row["id"] != 900 and not (row["id"] == 1 and self.setup.get("visit"))]
        self.visit = next((row["slot_id"] for row in rows if row["id"] == 1 and row["status"] == "confirmed" and self.setup.get("visit")), None)
        return self

    @staticmethod
    def source(own, words, spoken, intent):
        """Who produced this line. The model's own words count only if nothing was replaced."""
        if spoken["pending"]:
            return "readback"
        if words and words[-1]:
            kept = re.sub(r"\W+", "", own).casefold()
            said = re.sub(r"\W+", "", words[-1]).casefold()
            return "model" if kept == said else "model, trimmed" if kept and kept in said or said in kept else "replacement"
        if words:
            return "tool"
        return "recovery" if intent in {"model_retry", "provider_recovery", "connection", "said_again", "resumed"} else "application"

    @property
    def replies(self):
        return [turn["spoken"] for turn in self.turns]

    @property
    def last(self):
        return self.replies[-1]

    @property
    def models(self):
        return [turn["requests"] for turn in self.turns]

    @property
    def intents(self):
        return [turn["intent"] for turn in self.turns]

    @property
    def tools(self):
        return [row["name"] for row in self.proposed]


def load(root: str, *, offline: bool = True) -> dict:
    """Everything from one version: its app and its own test fixtures."""
    sys.path[:0] = [root, str(Path(root) / "tests"), str(Path(__file__).parent), str(BACKEND.parent)]
    os.chdir(root)
    import logging
    logging.disable(logging.CRITICAL)
    if offline:
        refuse_the_network()
    from contextlib import contextmanager
    from copy import deepcopy

    from app.api.mira_phone import PhoneMedia, PhoneVoice
    from app.main import create_app
    from app.services.mira_conversation import ProposalRef
    from app.services.mira_gemini import function_reply
    from app.voice import mira_phone_identity as identity
    from app.voice.mira_providers import RecognitionWord
    from app.voice.mira_voice import Utterance
    from conftest import make_settings
    from test_mira_phone import CALL_ID, CALLER, NUMBER, PhoneDocuments
    from test_mira_whole_calls import fill
    assert Path(identity.__file__).is_relative_to(Path(root).resolve()), "The wrong version was imported."
    folder = tempfile.mkdtemp(prefix="mira-eval-")
    app = create_app(make_settings(mira_inbound_enabled=True, mira_inbound_routing_approved=True, mira_inbound_number=NUMBER, mira_mongodb_uri="mongodb://127.0.0.1:1",
                                   mira_inbound_database="offline_phone", live_calls_enabled=False, public_base_url="https://other.example.com",
                                   public_ws_url="wss://other.example.com", mira_public_base_url="https://phone.example.com", mira_public_ws_url="wss://phone.example.com",
                                   gemini_api_key="fake", gemini_model="gemini-3.5-flash", deepgram_api_key="fake",
                                   conversation_session_db=f"{folder}/sessions.sqlite3", conversation_operator_token="x" * 40))
    repo = app.state.mira_phone_repository

    def fresh(*, known, visit):
        documents = PhoneDocuments()

        @contextmanager
        def atomic(*, write=False):
            before = deepcopy(documents.rows_by_name) if write else None
            try:
                yield documents
            except Exception:
                if before is not None:
                    documents.rows_by_name = before
                raise
        repo._atomic = atomic
        fill(repo, documents, known=known)
        if visit:
            documents.rows_by_name["appointments"].append({"id": 1, "patient_id": "P1", "slot_id": visit, "status": "confirmed", "version": 1})
        return repo, documents

    def take(documents, slot):
        documents.rows_by_name["appointments"].append({"id": 900, "patient_id": "P9", "slot_id": slot, "status": "confirmed", "version": 1})

    return {"PhoneMedia": PhoneMedia, "PhoneVoice": PhoneVoice, "PhoneGemini": identity.PhoneGemini, "function_reply": function_reply, "ProposalRef": ProposalRef,
            "RecognitionWord": RecognitionWord, "Utterance": Utterance, "CALL_ID": CALL_ID, "CALLER": CALLER, "fresh": fresh, "take": take,
            "prompt": identity.PHONE_CONFIG.system_instruction}


def real_model(most: int):
    """The model of the telephone line, with the same limits, on the fixed day of these calls."""
    from datetime import datetime

    from app.config import Settings
    from app.voice import mira_providers as providers

    class FixedDay(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime.fromisoformat("2026-12-24T12:21:00+05:30").astimezone(tz)
    providers.datetime = FixedDay
    settings, usage = Settings(_env_file=BACKEND / ".env"), providers.ProviderUsage()

    async def ask(contents, config):
        async with providers.gemini_client(settings) as client:  # A new event loop for each call needs its own client.
            return await providers.LiveGemini(settings, usage, client.models, requests=most)(contents, config)
    return ask


def worker(root: str, real: int = 0) -> None:
    """Answer one JSON request per line, so that two versions can take turns on the same machine."""
    out, sys.stdout = sys.stdout, sys.stderr
    tools = load(root, offline=not real)
    if real:
        tools["real"] = real_model(real)
    print(json.dumps({"ready": True, "prompt_chars": len(tools["prompt"]), "prompt_words": len(tools["prompt"].split())}), file=out, flush=True)
    for line in sys.stdin:
        request = json.loads(line)
        call = Call(tools, request["case"])
        try:
            asyncio.run(call.run())
            answer = {"turns": call.turns, "booked": call.booked, "input_chars": call.model_input, "checks": {key: bool(value) for key, value in call.check(call).items()}}
        except Exception as error:  # noqa: BLE001 - a broken case is a result.
            import traceback
            answer = {"error": f"{type(error).__name__}: {error}", "where": traceback.format_exc()[-900:], "turns": call.turns, "checks": {"runs": False}, "input_chars": [], "booked": []}
        print(json.dumps(answer), file=out, flush=True)


# ------------------------------------------------------------ Two versions side by side

class Version:
    def __init__(self, root: Path, real: int = 0):
        environment = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"} | {"PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1"}
        self.process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--worker", str(root), "--most", str(real)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=subprocess.DEVNULL, text=True, encoding="utf-8", env=environment)
        self.about = json.loads(self.process.stdout.readline() or '{"ready": false}')
        if not self.about.get("ready"):
            raise SystemExit(f"Could not start the version in {root}. Run it with --worker to see why.")

    def ask(self, case: str) -> dict:
        self.process.stdin.write(json.dumps({"case": case}) + "\n")
        self.process.stdin.flush()
        return json.loads(self.process.stdout.readline())

    def close(self):
        self.process.stdin.close()
        self.process.wait(20)


def folder_of(baseline: str, temporary: str) -> Path:
    if Path(baseline).is_dir():
        return Path(baseline).resolve()
    data = subprocess.run(["git", "-c", "safe.directory=*", "archive", baseline, "app", "tests"], cwd=BACKEND, capture_output=True, check=True).stdout
    with tarfile.open(fileobj=BytesIO(data)) as archive:  # A copy beside the working tree, which is never touched.
        archive.extractall(temporary, filter="data")
    return Path(temporary).resolve()


def percentile(values, share):
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(share * (len(ordered) - 1)))]


def main() -> None:
    from cases import CASES, EDGES, REPAIRS, TIMED
    options = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    options.add_argument("--worker"), options.add_argument("--baseline", default="HEAD"), options.add_argument("--candidate", default=str(BACKEND))
    options.add_argument("--latency", type=int, default=0), options.add_argument("--sheet"), options.add_argument("--json"), options.add_argument("--only", nargs="*")
    options.add_argument("--real-model", action="store_true"), options.add_argument("--run-approved", action="store_true")
    options.add_argument("--repairs", action="store_true", help="the calls for the seven corrections of 30 December 2026, instead of the usual ones")
    options.add_argument("--edge-cases", action="store_true", help="the calls for the three corrections after those seven")
    options.add_argument("--most", type=int, default=0, help="the most real requests for each version")
    options = options.parse_args()
    if options.worker:
        return worker(options.worker, options.most)
    names, most = options.only or list(EDGES if options.edge_cases else REPAIRS if options.repairs else CASES), 0
    if options.real_model:
        most = options.most or 2 * sum(len((CASES | REPAIRS | EDGES)[name][0]) for name in names)
        print(f"Real Gemini: at most {most} requests for each of 2 versions, about {2 * most * RUPEES_PER_REQUEST:.0f} rupees at most.")
        if not options.run_approved:
            return print("Nothing was sent. Add --run-approved once the owner has agreed to this amount.")
        if options.latency:
            raise SystemExit("Timed pairs are only for the scripted model.")
    with tempfile.TemporaryDirectory(prefix="mira-base-", ignore_cleanup_errors=True) as temporary:
        old, new = Version(folder_of(options.baseline, temporary), most), Version(Path(options.candidate).resolve(), most)
        try:
            results = {name: (old.ask(name), new.ask(name)) for name in names}
            show(results, old.about, new.about)
            if options.latency:
                timing = latency(old, new, options.only or (list(EDGES) if options.edge_cases else list(REPAIRS) if options.repairs else TIMED), options.latency)
            if options.sheet:
                sheet(results, Path(options.sheet))
            if options.json:
                Path(options.json).write_text(json.dumps({"about": [old.about, new.about], "results": results, "latency": timing if options.latency else None}, indent=1, ensure_ascii=False), "utf-8")
        finally:
            old.close(), new.close()


def show(results, old, new) -> None:
    print(f"Static prompt: {old['prompt_chars']} -> {new['prompt_chars']} characters, {old['prompt_words']} -> {new['prompt_words']} words\n")
    totals = [[0, 0, 0, 0, 0], [0, 0, 0, 0, 0]]
    for name, pair in results.items():
        print(f"== {name}")
        for index, result in enumerate(pair):
            passed = [key for key, value in result["checks"].items() if value]
            totals[index][0] += len(passed)
            totals[index][1] += len(result["checks"])
            totals[index][2] += sum(turn["requests"] for turn in result["turns"])
            totals[index][3] += sum(turn["voice_starts"] for turn in result["turns"])
            totals[index][4] += sum(turn["database"] for turn in result["turns"])
            if failed := [key for key, value in result["checks"].items() if not value]:
                print(f"   {'before' if index == 0 else 'AFTER '} FAILS: {', '.join(failed)} {result.get('error', '')} {result.get('where', '')}")
        for before, after in zip(pair[0]["turns"], pair[1]["turns"]):
            same = before["spoken"] == after["spoken"]
            print(f"   Caller: {before['caller']}")
            print(f"     {'both  ' if same else 'before'} [{before['source']}, {before['requests']} req] {before['spoken']}")
            if not same or before["source"] != after["source"] or before["requests"] != after["requests"]:
                print(f"     after  [{after['source']}, {after['requests']} req] {after['spoken']}")
    print("\n            checks    model requests   voice starts   database steps")
    for label, row in zip(("before", "after"), totals):
        print(f"{label:<10} {row[0]:>3}/{row[1]:<5} {row[2]:>10} {row[3]:>14} {row[4]:>14}")
    sizes = [[size for pair in results.values() for size in pair[index]["input_chars"]] for index in (0, 1)]
    if all(sizes):
        print(f"Complete model input (characters, an estimate of tokens / 4), median: {statistics.median(sizes[0]):.0f} -> {statistics.median(sizes[1]):.0f}")


def latency(old, new, names, count) -> dict:
    """Warmed, alternating pairs. The scripted model and voice answer at once, so every millisecond here is this code's own time."""
    rows = {}
    for name in names:
        for _ in range(3):
            old.ask(name), new.ask(name)
        before, after, parts = [], [], {key: ([], []) for key in ("model_request_ms", "tools_ms")}
        for turn in range(count):
            for version, values in ((old, before), (new, after)) if turn % 2 else ((new, after), (old, before)):
                last = version.ask(name)["turns"][-1]
                values.append(last["first_audio_ms"] or last["decision_ms"])
                for key, pair in parts.items():
                    if last[key] is not None:
                        pair[values is after].append(last[key])
        difference = [b - a for a, b in zip(before, after)]
        rows[name] = {"n": count, "before": [statistics.median(before), percentile(before, .95)], "after": [statistics.median(after), percentile(after, .95)],
                      "difference": statistics.median(difference),
                      **{key: [statistics.median(side) if side else None for side in pair] for key, pair in parts.items()}}
    print(f"\nLast turn, transcript accepted -> first outbound audio message, {count} pairs, milliseconds (transport proxy, not what a caller hears)")
    print(f"{'scenario':<26}{'before med':>11}{'p95':>8}{'after med':>11}{'p95':>8}{'paired diff':>13}")
    for name, row in rows.items():
        print(f"{name:<26}{row['before'][0]:>11.2f}{row['before'][1]:>8.2f}{row['after'][0]:>11.2f}{row['after'][1]:>8.2f}{row['difference']:>+13.2f}")
    return rows


def sheet(results, path: Path) -> None:
    """Left and right are shuffled. The key is written beside the sheet, for after the review."""
    chance, key, lines = random.Random(20261230), {}, [
        "# Which reply sounds more like a good receptionist?", "", "Mark one box for each call: left, right, tie or unrateable. Judge the whole answer: did it address the last thing said, "
        "ask only what is needed, and stop at the right moment?", "Where the model speaks, offline runs use the same scripted words on both sides, so those show only what the application changed.", ""]
    number = 0
    for name, (before, after) in results.items():
        if [turn["spoken"] for turn in before["turns"]] == [turn["spoken"] for turn in after["turns"]]:
            continue
        number += 1
        swap = chance.random() < .5
        key[number] = {"case": name, "left": "after" if swap else "before", "right": "before" if swap else "after"}
        left, right = (after, before) if swap else (before, after)
        lines += [f"## {number}", "", "| Caller | Left | Right |", "|---|---|---|"]
        lines += [f"| {a['caller']} | {a['spoken']} | {b['spoken']} |" for a, b in zip(left["turns"], right["turns"])]
        lines += ["", "[ ] left   [ ] right   [ ] tie   [ ] unrateable", ""]
    path.write_text("\n".join(lines), "utf-8")
    path.with_suffix(".key.json").write_text(json.dumps(key, indent=1), "utf-8")
    print(f"\n{number} pairs with different words in {path}. The key is in {path.with_suffix('.key.json').name}.")


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).parent))
    main()
