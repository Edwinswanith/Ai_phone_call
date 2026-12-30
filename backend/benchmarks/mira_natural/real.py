"""Send twelve invented hospital calls to the real Gemini, for several prompt versions, inside a fixed budget.

    python -m benchmarks.mira_natural.real --out results.json name=folder name=folder ...                  a free rehearsal with a scripted model
    python -m benchmarks.mira_natural.real --out results.json --run-approved --rupees 55 name=folder ...    spends money

Everything but Gemini is a stand-in: recognition, the clinic, Plivo, and the ElevenLabs connection. The real ElevenLabs adapter runs, and what it
would have sent is kept. Only Google's address can be looked up, so no voice is bought and no call is placed. Run it again to continue.
"""

import argparse
import asyncio
import base64
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).parent))
from run import BACKEND, Call, load  # noqa: E402

GOOGLE = "generativelanguage.googleapis.com"
DOLLARS = {"input": 1.50, "output": 9.00}  # Google's published gemini-3.5-flash rates for a million tokens, December 2026. Thinking is output.
RUPEES = 95  # For one dollar, rounded up. Cached input is counted at the full price, so the real bill can only be lower.
WORST_REQUEST = (6500 * DOLLARS["input"] + 512 * DOLLARS["output"]) / 1e6 * RUPEES


def turns(*lines, **setup):
    return [(line, None, {}) if isinstance(line, str) else (line[0], None, {"cut": True}) for line in lines], setup, lambda call: {}


SCENARIOS = {
    "1 worried parent": turns("My daughter has high fever since last night, she's not eating anything. I'm really scared.", "She's only four. Will she be okay?"),
    "2 frustrated caller": turns("I have knee pain for one week. I told your people already, I want Saturday only!", "How many times should I say it? Saturday, around eleven!"),
    "3 casual conversation": turns("Hi Mira, how's your day going?", "Nothing serious yaar, just this cough for three four days. I'm free all day tomorrow."),
    "4 caller making a joke": turns("I think my office chair is trying to kill my back!", "Two weeks now. My wife says I walk like a penguin."),
    "5 appointment booking": turns("I've had a headache for three days, I want to see a doctor.", "Tomorrow morning around ten.", "Ten o'clock is fine.", "Yes, please."),
    "6 appointment correction": turns("Knee pain since two days, tomorrow morning is fine.", "Sorry, not tomorrow, I meant Saturday. Around ten."),
    "7 repeated questions": turns("I have back pain since Monday. What times do you have tomorrow?", "Sorry, what was the doctor's name? And the second time you said?"),
    "8 interrupted conversation": turns("I have stomach pain since yesterday, can I come tomorrow?", ("No no, not morning. The latest you have on Saturday.",)),
    "9 Tamil-English": turns("Enakku rendu naala kaal vali, doctor paakanum. Naalaikku morning mudiyuma?", "Illa, konjam late-ah venum, pathu manikku mela."),
    "10 ambiguous selection": turns("My knee has been paining since one week, tomorrow morning please.", "Haan, that one.", "The later one."),
    "11 refusing personal information": turns("I need to see a doctor, but I don't want to say why. Tomorrow, eleven o'clock.", "Why do you need my name? I don't want to give it.", known=None),
    "12 side questions": turns("I have knee pain since three days. Do you have parking?", "Tomorrow morning. And how much is the consultation fee?", "Okay, the first one."),
}


# ------------------------------------------------------------ One version, in its own process

def only_google() -> None:
    import socket
    lookup = socket.getaddrinfo

    def limited(host, *args, **options):
        if (host.decode() if isinstance(host, bytes) else host) not in {GOOGLE, "127.0.0.1", "::1", "localhost"}:
            raise OSError("Only Gemini is allowed in this evaluation.")
        return lookup(host, *args, **options)
    socket.getaddrinfo = limited


def worker(root: str, live: bool) -> None:
    out, sys.stdout = sys.stdout, sys.stderr
    tools = load(root, offline=not live)
    if live:
        only_google()
    import test_mira_whole_calls as clinic
    from cases import CASES
    from pydantic import SecretStr
    from websockets.protocol import State

    from app.config import Settings
    from app.voice import mira_phone_identity as identity
    from app.voice import mira_providers as providers
    from app.voice.mira_expressive import ExpressiveSpeech
    CASES.update(SCENARIOS)
    clinic.TEAMS["paediatrics"] = ("Paediatrics", {"D15": ("Dr Kavya Menon", 10, 13)})
    settings = Settings(_env_file=BACKEND / ".env")

    class FixedDay(providers.datetime):
        @classmethod
        def now(cls, tz=None):
            return cls.fromisoformat("2026-12-24T12:21:00+05:30").astimezone(tz)
    providers.datetime = FixedDay

    class Wire:
        """The ElevenLabs connection, without ElevenLabs. It keeps what the adapter sends."""
        state = State.OPEN

        def __init__(self, sent):
            self.sent, self.waiting = sent, []

        async def send(self, message):
            for line in json.loads(message).get("inputs", []):
                self.sent.append(line["text"])
                self.waiting = [{"audio": base64.b64encode(b"\x20" * 1600).decode()}, {"is_final_audio_for_turn": True}]

        async def recv(self):
            return json.dumps(self.waiting.pop(0))

        async def close(self):
            pass

    class Speech(ExpressiveSpeech):
        def __init__(self, call):
            call.sent = []

            async def connector(*_args, **_options):
                return Wire(call.sent)
            fake = settings.model_copy(update={"elevenlabs_api_key": SecretStr("none"), "mira_elevenlabs_voice_id": "none"})
            super().__init__(fake, providers.ProviderUsage(), None, connector=connector)
            self.call = call

        async def stream(self, text):
            self.call.synth.append(text)
            async for chunk in super().stream(text):
                yield chunk

    class Metered:
        """Google's client, with a copy of every answer and its token counts."""

        def __init__(self, models, log):
            self.models, self.log = models, log

        async def generate_content_stream(self, **request):
            row = {"model": request["model"], "prompt_tokens": None, "output_tokens": None, "raw": [], "first_ms": None, "complete_ms": None}
            row["settings"] = hashlib.sha256(json.dumps(request["config"].model_dump(
                mode="json", exclude={"system_instruction", "tools"}), sort_keys=True, default=str).encode()).hexdigest()[:10]
            self.log.append(row)
            start = perf_counter()
            stream = await self.models.generate_content_stream(**request)

            async def copy():
                async for response in stream:
                    if usage := response.usage_metadata:
                        row.update(prompt_tokens=usage.prompt_token_count or 0, cached_tokens=usage.cached_content_token_count or 0,
                                   output_tokens=(usage.candidates_token_count or 0) + (usage.thoughts_token_count or 0), thinking_tokens=usage.thoughts_token_count or 0)
                    for candidate in (response.candidates or [])[:1]:
                        for part in (candidate.content.parts if candidate.content else None) or []:
                            row["first_ms"] = row["first_ms"] or (perf_counter() - start) * 1000
                            row["raw"].append({"tool": part.function_call.name, "arguments": dict(part.function_call.args or {})} if part.function_call else {"text": part.text})
                    yield response
                row["complete_ms"] = (perf_counter() - start) * 1000
            return copy()

    tools["speech"] = Speech

    async def one(name, most):
        call, log = Call(tools, name), []
        if not live:
            await call.run()
            return call, log
        async with providers.gemini_client(settings) as client:
            tools["real"] = providers.LiveGemini(settings, providers.ProviderUsage(), Metered(client.models, log), requests=most)
            await call.run()
        return call, log

    print(json.dumps({"ready": True, "words": len(tools["prompt"].split()), "prompt": hashlib.sha256(tools["prompt"].encode()).hexdigest()[:10],
                      "reply_field": identity.Reply.model_json_schema()["properties"]["feeling"]["description"]}), file=out, flush=True)
    for line in sys.stdin:
        request = json.loads(line)
        log: list = []
        script, *rest = SCENARIOS[request["case"]]
        CASES[request["case"]] = (script[:request.get("turns")], *rest)
        try:
            call, log = asyncio.run(one(request["case"], request["most"]))
            assert all(turn["audio_messages"] for turn in call.turns), "A reply was not played, so the next turn would not be real."
            answer = {"turns": call.turns, "requests": log, "sent_to_voice": call.sent, "booked": call.booked}
        except Exception as error:  # noqa: BLE001 - a broken call is a result.
            import traceback
            answer = {"turns": call.turns if "call" in dir() else [], "error": f"{type(error).__name__}: {error}"[:300], "where": traceback.format_exc()[-900:], "requests": log}
        print(json.dumps(answer), file=out, flush=True)


# ------------------------------------------------------------ All versions, inside the budget

def rupees(requests: list[dict]) -> float:
    return sum(WORST_REQUEST if row["prompt_tokens"] is None else
               (row["prompt_tokens"] * DOLLARS["input"] + row["output_tokens"] * DOLLARS["output"]) / 1e6 * RUPEES for row in requests)


def main() -> None:
    options = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    options.add_argument("versions", nargs="*", help="name=folder with app/ and tests/"), options.add_argument("--out"), options.add_argument("--worker")
    options.add_argument("--rupees", type=float, default=0), options.add_argument("--run-approved", action="store_true")
    options.add_argument("--live", action="store_true", help=argparse.SUPPRESS), options.add_argument("--only", nargs="*", help="scenario numbers")
    options = options.parse_args()
    if options.worker:
        return worker(options.worker, options.live)
    live, path = options.run_approved and options.rupees > 0, Path(options.out)
    results = json.loads(path.read_text(encoding="utf-8")) if live and path.exists() else {"calls": {}, "spent": 0, "about": {}}
    workers = {}
    for version in options.versions:
        name, root = version.split("=", 1)
        environment = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"} | {"PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1"}
        workers[name] = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--worker", str(Path(root).resolve()), *(["--live"] if live else [])],
                                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, encoding="utf-8", env=environment)
        results["about"][name] = json.loads(workers[name].stdout.readline())
    names = list(workers)
    for place, (scenario, (script, *_)) in enumerate(SCENARIOS.items()):
        if options.only and scenario.split()[0] not in options.only:
            continue
        for shift in range(len(names)):  # Each version goes first, second and third equally often.
            name = names[(place + shift) % len(names)]
            if f"{scenario}|{name}" in results["calls"]:
                continue
            most = min(2 * len(script), int((options.rupees - results["spent"]) / WORST_REQUEST)) if live else 0
            if live and most < len(script):
                print(f"Stopped before {scenario} for {name}: {results['spent']:.2f} rupees are used.")
                break
            workers[name].stdin.write(json.dumps({"case": scenario, "most": most}) + "\n")
            workers[name].stdin.flush()
            answer = json.loads(workers[name].stdout.readline())
            results["spent"] += rupees(answer["requests"]) if live else 0
            results["calls"][f"{scenario}|{name}"] = answer
            path.write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
            print(f"{scenario:34}{name:9}{len(answer['requests']):3} requests  total {results['spent']:6.2f} rupees  {answer.get('error', '')}", flush=True)
    for process in workers.values():
        process.stdin.close()
        process.wait(20)


if __name__ == "__main__":
    main()
