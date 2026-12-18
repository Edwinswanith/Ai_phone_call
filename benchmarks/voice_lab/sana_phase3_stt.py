"""Matched Sana recognition trials, isolated from the calling application."""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import json
import os
import re
import statistics
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlencode

from websockets.asyncio.client import connect

from app.config import get_settings
from app.voice.interview import GATE_FILLER, identity_decision, normalized
from app.voice.recognition import technical_keyterms

PRIVATE = Path("benchmarks/layer_audit/_local")
INDIA = "wss://api.in.deepgram.com"
SARVAM = "wss://api.sarvam.ai/speech-to-text-realtime/ws"


@dataclass(frozen=True)
class Adapter:
    provider: str
    origin: str
    model: str
    packet_ms: int

    def uri(self, rate: int, encoding: str) -> str:
        params = {"model": self.model, "sample_rate": rate, "encoding": encoding}
        if self.model == "nova-3":
            params.update(language="en-IN", endpointing=600, interim_results="true", smart_format="true")
        if self.provider == "sarvam":
            params.update(language_code="en-IN", mode="transcribe", return_timestamps="true")
        else:
            params.update(mip_opt_out="true")
        return self.origin + "?" + urlencode(params)

    def frame(self, audio: bytes) -> bytes | str:
        if self.provider == "sarvam":
            return json.dumps({"event": "audio_input", "audio": base64.b64encode(audio).decode("ascii")})
        return audio

    def final(self, packet: dict) -> tuple[str, bool] | None:
        if self.model == "nova-3" and packet.get("type") == "Results" and packet.get("is_final"):
            alternatives = packet.get("channel", {}).get("alternatives") or [{}]
            return alternatives[0].get("transcript", ""), bool(packet.get("speech_final"))
        if self.model == "flux-general-en" and packet.get("type") == "TurnInfo" and packet.get("event") == "EndOfTurn":
            return packet.get("transcript", ""), True
        if self.provider == "sarvam" and packet.get("event") == "transcript.final":
            return packet.get("text", ""), True
        return None


ADAPTERS = {
    "nova-baseline": Adapter("deepgram", INDIA + "/v1/listen", "nova-3", 20),
    "nova-bounded": Adapter("deepgram", INDIA + "/v1/listen", "nova-3", 20),
    "flux": Adapter("deepgram", INDIA + "/v2/listen", "flux-general-en", 80),
    "sarvam": Adapter("sarvam", SARVAM, "saaras:v4", 100),
}


def word_errors(reference: str, observed: str) -> dict:
    expected, heard = normalized(reference).split(), normalized(observed).split()
    row = list(range(len(heard) + 1))
    for index, word in enumerate(expected, 1):
        previous, row = row, [index]
        for column, other in enumerate(heard, 1):
            row.append(min(row[-1] + 1, previous[column] + 1, previous[column - 1] + (word != other)))
    return {"word_errors": row[-1], "reference_words": len(expected),
            "wer": round(row[-1] / len(expected), 4) if expected else None}


async def configure_keyterms(socket, terms: tuple[str, ...]) -> None:
    await socket.send(json.dumps({"type": "Configure", "keyterms": list(terms)}))
    async with asyncio.timeout(5):
        while True:
            event = json.loads(await socket.recv())
            if event.get("type") == "ConfigureFailure":
                raise RuntimeError("Deepgram rejected the technical vocabulary update.")
            if event.get("type") == "ConfigureSuccess":
                if set(event.get("keyterms", ())) != set(terms):
                    raise RuntimeError("Deepgram applied a different vocabulary.")
                return


async def transcribe(adapter: Adapter, audio: bytes, key: str, rate: int, encoding: str,
                     terms: tuple[str, ...]) -> dict:
    headers = ({"api-subscription-key": key} if adapter.provider == "sarvam" else {"Authorization": "Token " + key})
    width = 1 if encoding == "mulaw" else 2
    packet_size = rate * width * adapter.packet_ms // 1000
    finals, endpoints = [], []
    speech_start = 0.0
    billed_seconds = None
    draining = False
    drained_finals = 0
    async with asyncio.timeout(22):
        async with connect(adapter.uri(rate, encoding), additional_headers=headers, open_timeout=6, close_timeout=1) as socket:
            if terms:
                await configure_keyterms(socket, terms)

            async def receive():
                nonlocal billed_seconds, drained_finals
                async for raw in socket:
                    event = json.loads(raw)
                    if event.get("type") == "Error" or event.get("event") == "error" and event.get("is_fatal"):
                        raise RuntimeError("Provider reported a streaming error.")
                    if event.get("event") == "session.end":
                        billed_seconds = event.get("audio_duration_s")
                        return
                    if final := adapter.final(event):
                        transcript, endpoint = final
                        if transcript:
                            finals.append(transcript)
                        if draining and transcript:
                            drained_finals += 1
                        if endpoint and not draining:
                            endpoints.append(round((time.monotonic() - speech_start) * 1000, 1))

            async with asyncio.TaskGroup() as tasks:
                reader = tasks.create_task(receive())
                speech_start = time.monotonic()
                silence = b"\xff" if encoding == "mulaw" else b"\0"
                stream = audio + silence * (rate * width * 2)
                for offset in range(0, len(stream), packet_size):
                    await socket.send(adapter.frame(stream[offset:offset + packet_size]))
                    await asyncio.sleep(adapter.packet_ms / 1000)
                draining = True
                await socket.send('{"event":"end"}' if adapter.provider == "sarvam" else '{"type":"CloseStream"}')
                async with asyncio.timeout(5):
                    await reader
    return {"transcript": " ".join(finals), "endpoint_after_stream_start_ms": endpoints,
            "billed_seconds": billed_seconds, "configure_acknowledged": bool(terms), "drained_finals": drained_finals}


def load_plan(manifest: Path, arms: list[str], paths: list[str]) -> tuple[str, dict, list[dict]]:
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    samples = payload["samples"]
    if not 1 <= len(samples) <= 48 or len({item["id"] for item in samples}) != len(samples):
        raise ValueError("Provide 1–48 unique samples.")
    hashes = {}
    for item in samples:
        if item.get("phase") not in {"opening", "technical"} or item.get("dataset") != "held-out":
            raise ValueError("Use the held-out partition and identify the phase.")
        if item.get("source") not in {"human", "synthetic"} or item.get("repeats", 1) not in {1, 2}:
            raise ValueError("Identify the sample source and use one or two repeats.")
        asset = (manifest.parent / item["file"]).resolve()
        if asset.stat().st_size > 10_000_000:
            raise ValueError("Audio sample exceeds 10 MB.")
        hashes[item["id"]] = hashlib.sha256(asset.read_bytes()).hexdigest()
    count = sum(item.get("repeats", 1) * len(set(paths) & set(item.get("paths", paths))) for item in samples)
    if not count:
        raise ValueError("No held-out samples match the selected audio paths.")
    # Eight seconds of source audio plus up to two seconds of endpointing silence.
    minutes = count * 10 / 60
    plan = {"arms": arms, "paths": paths, "clips": len(samples), "runs_per_arm": count,
            "max_audio_minutes_per_arm": round(minutes, 2), "maximum_runtime_seconds": 22 * count * len(arms),
            "deepgram_usd_ceiling_estimate": round(.015 * minutes * sum(ADAPTERS[a].provider == "deepgram" for a in arms), 2),
            "sarvam_inr_ceiling_estimate": round(.60 * minutes * sum(a == "sarvam" for a in arms), 2), "hashes": hashes}
    identifier = hashlib.sha256(json.dumps([payload, plan], sort_keys=True).encode()).hexdigest()[:16]
    return identifier, plan, samples


def decode(asset: Path, path: str, ffmpeg: str) -> tuple[bytes, int, str]:
    rate, encoding, fmt, width = (8000, "mulaw", "mulaw", 1) if path == "telephone" else (16000, "linear16", "s16le", 2)
    data = subprocess.run([ffmpeg, "-nostdin", "-v", "error", "-i", str(asset), "-t", "8.1", "-ac", "1", "-ar", str(rate),
                           "-f", fmt, "-"], check=True, capture_output=True, timeout=6).stdout
    if not data or len(data) > rate * width * 8:
        raise ValueError("Each source clip must be nonempty and at most eight seconds.")
    return data, rate, encoding


async def run(plan_id: str, manifest: Path, plan: dict, samples: list[dict], approved_human: list[str], destination: Path):
    settings = get_settings()
    if settings.sana_live_enabled or settings.sana_personal_test_number:
        raise ValueError("Pause Sana phone calling before running the comparison.")
    keys = {"deepgram": settings.deepgram_api_key.get_secret_value() if settings.deepgram_api_key else None,
            "sarvam": os.getenv("SARVAM_API_KEY")}
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    terms = technical_keyterms(payload.get("job_description", ""), payload.get("resume", ""))
    work = []
    for sample in samples:
        for path in plan["paths"]:
            if path not in sample.get("paths", plan["paths"]):
                continue
            audio, rate, encoding = decode(manifest.parent / sample["file"], path, settings.ffmpeg_path)
            for arm in plan["arms"]:
                adapter = ADAPTERS[arm]
                if not keys[adapter.provider]:
                    raise ValueError(f"Credentials missing for {adapter.provider}.")
                if sample["source"] == "human" and (adapter.provider not in approved_human
                        or adapter.provider not in sample.get("authorized_providers", [])):
                    raise ValueError(f"Human-audio permission missing for {adapter.provider}.")
                work.append((sample, path, arm, adapter, audio, rate, encoding))
    destination.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with destination.open("x", encoding="utf-8") as output:
        output.write(json.dumps({"plan_id": plan_id, **plan}) + "\n")
        async with asyncio.timeout(plan["maximum_runtime_seconds"] + 5):
            for sample, path, arm, adapter, audio, rate, encoding in work:
                vocabulary = terms if arm == "nova-bounded" and sample["phase"] == "technical" else ()
                for repeat in range(sample.get("repeats", 1)):
                    try:
                        result = await transcribe(adapter, audio, keys[adapter.provider], rate, encoding, tuple(vocabulary))
                        result.update(word_errors(sample["reference"], result["transcript"]))
                        result["missing_critical_terms"] = [
                            term for term in sample.get("critical_terms", [])
                            if not re.search(r"\b" + re.escape(normalized(term)) + r"\b", normalized(result["transcript"]))
                        ]
                        if sample.get("expected_identity"):
                            reply = " ".join(GATE_FILLER.sub(" ", normalized(result["transcript"])).split())
                            result["identity_decision"], result["identity_reason"] = identity_decision(
                                result["transcript"], reply, sample["candidate_name"],
                            )
                            result["expected_identity"] = sample["expected_identity"]
                        if "speech_end_ms" in sample:
                            result["endpoint_after_reference_ms"] = [
                                round(value - sample["speech_end_ms"], 1) for value in result["endpoint_after_stream_start_ms"]
                            ]
                    except Exception as exc:
                        output.write(json.dumps({"sample": sample["id"], "path": path, "arm": arm,
                                                 "repeat": repeat, "infrastructure_failure": type(exc).__name__}) + "\n")
                        output.flush()
                        raise RuntimeError("Provider trial stopped. Partial results were saved. No automatic retry.") from exc
                    row = {"sample": sample["id"], "source": sample["source"], "path": path, "arm": arm,
                           "repeat": repeat, **result}
                    output.write(json.dumps(row, ensure_ascii=False) + "\n")
                    output.flush()
                    rows.append(row)
        groups = {}
        for row in rows:
            groups.setdefault(f"{row['source']}/{row['path']}/{row['arm']}", []).append(row)
        for key, items in groups.items():
            ref = sum(item["reference_words"] for item in items)
            times = [v for item in items for v in item.get("endpoint_after_reference_ms", [])]
            output.write(json.dumps({"group": key, "samples": len(items), "wer": sum(item["word_errors"] for item in items) / ref if ref else None,
                                     "median_endpoint_after_reference_ms": statistics.median(times) if times else None,
                                     "false_identity_advances": sum(item.get("identity_decision") == "yes" and item.get("expected_identity") not in {None, "yes"} for item in items),
                                     "false_identity_rejections": sum(item.get("identity_decision") != "yes" and item.get("expected_identity") == "yes" for item in items)}) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--arms", nargs="+", choices=list(ADAPTERS), default=["nova-baseline", "nova-bounded", "flux"])
    parser.add_argument("--paths", nargs="+", choices=["telephone", "wideband"], default=["telephone"])
    parser.add_argument("--approve", help="Use only the plan ID approved by the operator for billable execution")
    parser.add_argument("--approved-human-provider", action="append", choices=["deepgram", "sarvam"], default=[])
    args = parser.parse_args()
    if not args.manifest.resolve().is_relative_to(PRIVATE.resolve()):
        parser.error("Keep the manifest under the ignored local audit directory.")
    manifest = args.manifest.resolve()
    identifier, plan, samples = load_plan(manifest, list(dict.fromkeys(args.arms)), list(dict.fromkeys(args.paths)))
    print(json.dumps({"plan_id": identifier, **plan}, indent=2))
    if args.approve is not None:
        if args.approve != identifier:
            parser.error("Approval ID does not match this audio and comparison plan.")
        asyncio.run(run(identifier, manifest, plan, samples, args.approved_human_provider, PRIVATE / f"sana-phase3-{identifier}.jsonl"))


if __name__ == "__main__":
    main()
