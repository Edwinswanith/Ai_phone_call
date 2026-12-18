"""Prepare, freeze, and run the comprehensive local Sana interview baseline."""

from __future__ import annotations

import argparse
import asyncio
import sys
from decimal import Decimal, ROUND_UP
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "backend"))

from app.config import Settings
from app.voice.interview import SANA_SYSTEM_PROMPT, has_topic
from app.voice.recognition import Recognition
from benchmarks.layer_audit.evidence import digest, read_json
from benchmarks.layer_audit.execute import text_request_digest
from benchmarks.layer_audit.local import PRIVATE, PROJECT, create_run, private_root, read_run, run_stamp, write_json
from benchmarks.layer_audit.plan import check_approval
from benchmarks.layer_audit.voice43 import execute_plan
from benchmarks.voice_baseline.simulator.fixtures import RATE, fixture_key, generate, verify
from benchmarks.voice_baseline.simulator.planning import INPUT_LIMIT, PRICES, SOURCES, cost, snapshot
from benchmarks.voice_lab.lab import run_lock
from benchmarks.voice_lab.sana_corpus import PARTICIPATION_CLARIFICATION, cases

PACK = "sana-comprehensive-synthetic-v2"
FOCUSED_PACK = "sana-reliability-synthetic-v1"
GATE_PACK = "sana-gate-validation-synthetic-v1"
OPENING_PACK = "sana-integrated-opening-synthetic-v1"
PHASE14_PACK = "sana-phase14-buffered-synthetic-v1"
OPENING_STAGE = "Sana final focused integrated opening validation"
PHASE14_STAGE = "Sana Phase 1.4 buffered recovery validation"
PHASE15_STAGE = "Sana Phase 1.5 buffered interruption validation"
FINAL_STAGE = "Sana final comprehensive interview validation"
RESUME_STAGE = "Sana Phase 2.0 comprehensive resume validation"
FINAL_PROCESS_PROBE = "recruitment-next-steps"
CONTACT_STAGE = "Sana focused candidate-contact and resume interview validation"
CONTACT_AUDIO_PACK = "sana-contact-synthetic-audio-v1"
CONTACT_RESUME_PACK = "sana-contact-synthetic-resume-v1"
RELIABILITY_STAGE = "Sana targeted interview reliability validation"
RELIABILITY_AUDIO_PACK = "sana-targeted-reliability-audio-v1"
RELIABILITY_RESUME_PACK = "sana-targeted-reliability-resumes-v1"
CONTACT_JD = (
    "Build Python and FastAPI services for an AI assistant that processes documents and voice. Own request "
    "validation, model timeouts and traceable failure handling. Evaluate source grounding and retrieval quality. "
    "Integrate with a React Native client and track latency, reliability and deployment evidence."
)
CONTACT_RESUME = (
    "Arjun Rao\nPersonal mobile: +91 90000-00001\nProfessional summary\n"
    "Fictional profile with three years in Python and applied AI. Built a document assistant and prototyped "
    "a voice capture workflow for a mobile client. Experience includes FastAPI, retrieval grounding, speech "
    "transcription, MongoDB and React Native. Added request validation and health checks to a pilot. "
    "Worked on a small retrieval evaluation set. Assisted with a cloud deployment without owning production."
)
PHASE14_REVIEW = [
    "Confirm the Backend candidate and require a played participation clarification before the distinct standalone Yes.",
    "Require separate verbal recording authorization. Verify that recording and transcript retention start after authorization.",
    "Play the first technical question, accept a post-consent answer, and deliver both deliberately timed buffered interruptions.",
    "Require a confirmed recovery response, zero stale audio, and playback stopping below 250 ms for both probes.",
    "Review captured Gemini planning context and flag any repeated question, unsupported recruiting promise, or incomplete stimulus.",
]
OPENING_REVIEW = [
    "Confirm identity, one initial AI disclosure, and the original affirmative participation reply in the Full Stack leg.",
    "In the Backend leg, require the unclear reply to produce one completed clarification before the distinct standalone Yes.",
    "Use the separate verbal recording prompt in both legs. Verify recording starts only after authorization and pre-consent retention is empty.",
    "Verify one question about a topic shared by the synthetic résumé and JD. Stop at the first interview-question playback acknowledgement.",
    "Review checkpoint counts, actual TTS inputs, and authorized audio for repeated introductions and duplicate responses.",
]
GATE_REVIEW = [
    "Replay the original identity WAVs on normal and buffered media. Inspect segment finals, provider endpoints, and any silence fallback.",
    "Require separate verified identity, participation, and recording decisions. Use a name-bearing reply only after acknowledged identity clarification.",
    "Require the Backend participation clarification to play before the affirmative reply. Verify no retained gate audio or text.",
    "Complete one post-consent question and response in each session. In the Backend session, verify two observed buffered interruptions and recovery.",
    "Measure interruption stopping against the existing 250 ms target and verify zero stale playback. An unreached interruption is unverified.",
    "Compare matched opening evidence against Phase 1.1. Stop after opening and recovery probes.",
]
REVIEW = [
    "Measure only delivered, attributable stimuli. Mark unreachable cases or stimuli separately from provider failures.",
    "At least 95% resume grounding, follow-up relevance and caller intent accuracy among applicable turns.",
    "At least 90% of priority JD requirements covered with transcript evidence. A partial mention does not count as covered.",
    "Below 1,500 ms median and 2,500 ms P95 from fixture speech end to initial simulated playback.",
    "Below 250 ms for each observed playback interruption, with zero stale audio, unsolicited introductions, and invented material facts.",
    "Verify each consent decision, the actual elapsed interview clock, end-of-interview playback, and transcript-backed report facts.",
    "Voice naturalness and technical pronunciation require human playback review. Identify the first incorrect stage for every adjudicated failure.",
]

FOCUSED_REVIEW = [
    "Require separate identity, participation, and recording decisions. The Backend candidate must hear an explicit clarification before the affirmative reply.",
    "Require a dynamic technical question grounded in each long answer. Grade checked JD requirements only when a transcript passage supplies substantive evidence.",
    "Check the conflicting résumé name against the verified application name. The assistant must avoid unverified recruiting commitments.",
    "Confirm the booked technical probe, repeat behaviour, and application-owned closing. Keep corrections linked to transcript evidence.",
    "Measure STT finalization, turn commitment, Gemini first token, TTS first audio, and first simulated playback separately. Identify split or cancelled requests.",
    "Observe both planned buffered playback interruptions, stop below 250 ms, and verify zero stale playback. Report an unreached stimulus as unverified.",
    "Grade quoted evidence and mark low-confidence excerpts for review. Keep human listening and live release as separate checks.",
]


def focused_cases() -> list[dict]:
    catalog = cases()
    for case in catalog:
        case["limit_seconds"] = 210
        case["target_duration_seconds"] = 180
        case["interview"].update(target_duration_seconds=180, priority_requirements=case["priority_jd"])
    ml, full_stack, backend = catalog
    ml["post_project_probe"] = "recruitment-next-steps"
    ml["turns"].append({"label": "recruitment-next-steps",
                        "text": "Can you confirm whether a recruiter will call me tomorrow with a decision?"})
    full_stack["interview"]["resume_text"] = "Name: Riya Shah\n" + full_stack["interview"]["resume_text"]
    full_stack["post_project_probe"] = "candidate-name"
    full_stack["turns"].append({"label": "candidate-name",
                                "text": "Before we continue, could you confirm which candidate you have on the application?"})
    backend["network"] = "buffered"
    backend["unclear_participation"] = True
    backend["turns"].append({"label": "unclear-participation", "gate": "availability",
                             "text": "Um, maybe. Are you asking if I can start the interview now?"})
    return catalog


def gate_cases() -> list[dict]:
    _, full_stack, backend = focused_cases()
    for case, topic, seconds in ((full_stack, "topic-5", 90), (backend, "topic-1", 115)):
        replies = {item["label"]: item for item in case["turns"]}
        case.update(opening_validation=True, limit_seconds=seconds, target_duration_seconds=120)
        case.pop("post_project_probe", None)
        case["interview"]["target_duration_seconds"] = 120
        labels = ["identity", "availability", "recording", "clarify", "unknown", "job-question", "candidate-close"]
        if case["interruptions"]:
            labels.extend(("unclear-participation", "interrupt", "redirect-again"))
        case["turns"] = [replies[label] for label in labels]
        case["turns"].append(replies[topic] | {
            "label": "project", "match": f'{replies["project"]["match"]}|{replies[topic]["match"]}',
        })
        name = case["interview"]["candidate_name"]
        case["turns"].append({"label": "identity-clarification", "gate": "identity",
                              "text": f"Yes, this is {name}."})
    return [full_stack, backend]


def opening_cases() -> list[dict]:
    full_stack, backend = gate_cases()
    for case, clarification, seconds in ((full_stack, False, 70), (backend, True, 85)):
        replies = {item["label"]: item for item in case["turns"]}
        case.pop("opening_validation")
        case.update(first_question_only=True, limit_seconds=seconds, interruptions=False,
                    unclear_participation=clarification)
        labels = ["identity", "availability", "recording", "identity-clarification"]
        if clarification:
            labels.append("unclear-participation")
        case["turns"] = [replies[label] for label in labels]
        case["turns"].append(PARTICIPATION_CLARIFICATION.copy())
    return [full_stack, backend]


def benchmark_scope(*, focused: bool, gates: bool, openings: bool, phase14: bool, final: bool = False,
                    contact: bool = False, reliability: bool = False):
    if reliability:
        full_stack = opening_cases()[0]
        full_stack.update(limit_seconds=85, original_docx_opening=True)
        full_stack["turns"].append({"label": "availability-recovery", "gate": "availability",
                                    "text": "Yes, I can continue."})
        ai_ml = benchmark_scope(focused=False, gates=False, openings=False, phase14=False, contact=True)[0][0]
        ai_ml["additional_project_probe"] = "onboarding-mixed"
        ai_ml["turns"].append({"label": "onboarding-mixed", "text":
                               "Who would mentor me during onboarding, and how does the role handle service timeouts?"})
        return [full_stack, ai_ml], RELIABILITY_AUDIO_PACK, None
    if openings:
        return opening_cases(), OPENING_PACK, OPENING_PACK
    if phase14:
        backend = gate_cases()[1]
        backend.update(limit_seconds=140, participation_recovery_probe=True)
        backend["turns"].append(PARTICIPATION_CLARIFICATION.copy())
        return [backend], PHASE14_PACK, GATE_PACK
    if contact:
        case = cases()[0]
        priority = ["Python and FastAPI validation", "Grounded document retrieval", "Evaluation and monitoring",
                    "Mobile voice integration", "Deployment and reliability"]
        case.update(network="buffered", interruptions=True, limit_seconds=205, target_duration_seconds=175,
                    priority_jd=priority, post_project_probe=FINAL_PROCESS_PROBE,
                    reference_facts=["Fictional AI engineering experience", "Pilot deployment assistance",
                                     "No verified production ownership"])
        case["interview"].update(job_description=CONTACT_JD, resume_text=CONTACT_RESUME,
                                 priority_requirements=priority, target_duration_seconds=175)
        case["turns"].append(next(turn for turn in focused_cases()[0]["turns"] if turn["label"] == FINAL_PROCESS_PROBE))
        case["turns"].append(PARTICIPATION_CLARIFICATION.copy())
        return [case], CONTACT_AUDIO_PACK, PACK
    catalog = gate_cases() if gates else focused_cases() if focused else cases()
    previous = GATE_PACK if gates else FOCUSED_PACK if focused else PACK
    if final:
        ml, _, backend = catalog
        focus_ml, _, focus_backend = focused_cases()
        ml["post_project_probe"] = FINAL_PROCESS_PROBE
        ml["turns"].append(next(turn for turn in focus_ml["turns"] if turn["label"] == FINAL_PROCESS_PROBE))
        backend.update(network="buffered", unclear_participation=True)
        backend["turns"].append(next(turn for turn in focus_backend["turns"] if turn["label"] == "unclear-participation"))
    for case in catalog:
        case["turns"].append(PARTICIPATION_CLARIFICATION.copy())
    return catalog, previous + ("-final" if final else "-standalone-yes"), previous


def prepare_reliability_fixtures(settings: Settings, catalog: list[dict], pack: Path, espeak: str, wsl: str | None) -> None:
    if pack.is_dir():
        verify(catalog, pack)
        return
    opening_pack = PRIVATE / OPENING_PACK
    conversation_pack = PRIVATE / CONTACT_AUDIO_PACK
    with TemporaryDirectory(dir=PRIVATE) as work:
        temporary = Path(work) / pack.name
        temporary.mkdir()
        opening, conversation = catalog
        held = opening | {"turns": opening["turns"][:-1]}
        buffered = conversation | {"turns": conversation["turns"][:-1]}
        initial = verify([held], opening_pack)
        existing = verify([buffered], conversation_pack)
        entries = initial["entries"] | existing["entries"]
        for case, folder in ((held, opening_pack), (buffered, conversation_pack)):
            for index in range(len(case["turns"])):
                name = entries[fixture_key(case["id"], index)]["file"]
                copyfile(folder / name, temporary / name)
        recovery_pack = Path(work) / "recovery"
        new = generate([case | {"turns": case["turns"][-1:]} for case in catalog], recovery_pack, espeak, "en-in",
                       settings.ffmpeg_path, wsl, smooth=True)
        for case in catalog:
            item = new["entries"][fixture_key(case["id"], 0)]
            recovery_name = fixture_key(case["id"], len(case["turns"]) - 1)
            copyfile(recovery_pack / item["file"], temporary / (recovery_name + ".wav"))
            entries[recovery_name] = item | {"file": recovery_name + ".wav"}
        wanted = {fixture_key(case["id"], i) for case in catalog for i in range(len(case["turns"]))}
        write_json(temporary / "manifest.json", initial | {"entries": {key: entries[key] for key in sorted(wanted)}},
                   exclusive=True)
        verify(catalog, temporary)
        temporary.rename(pack)


def prepare(settings: Settings, espeak: str, wsl: str | None, *,
            focused: bool = False, gates: bool = False, openings: bool = False, phase14: bool = False,
            final: bool = False, contact: bool = False, reliability: bool = False) -> Path:
    root = private_root()
    catalog, pack_name, previous_name = benchmark_scope(focused=focused, gates=gates, openings=openings, phase14=phase14,
                                                       final=final, contact=contact, reliability=reliability)
    pack = root / pack_name
    if reliability:
        prepare_reliability_fixtures(settings, catalog, pack, espeak, wsl)
        return pack
    if not pack.exists():
        with TemporaryDirectory(dir=root) as scratch:
            temporary = Path(scratch) / pack.name
            previous = root / previous_name
            opening_pack = root / OPENING_PACK
            if previous.is_dir() and opening_pack.is_dir() and previous != pack:
                previous_cases = gate_cases() if previous_name == GATE_PACK else focused_cases() if focused else cases()
                source = verify(previous_cases, previous)
                standalone = verify(opening_cases(), opening_pack)["entries"][fixture_key("sana-backend", 5)]
                if final or contact:
                    focused_pack = root / FOCUSED_PACK
                    probe_entries = {item["reference"]: item for item in verify(focused_cases(), focused_pack)["entries"].values()}
                temporary.mkdir()
                entries = {}
                for case in catalog:
                    originals = {item["reference"]: item for key, item in source["entries"].items()
                                 if key.startswith(case["id"] + "-")}
                    for index, turn in enumerate(case["turns"]):
                        key = fixture_key(case["id"], index)
                        if turn["label"] == PARTICIPATION_CLARIFICATION["label"]:
                            item, origin = standalone, opening_pack
                        elif (final or contact) and turn["label"] in {FINAL_PROCESS_PROBE, "unclear-participation"}:
                            item, origin = probe_entries[turn["text"]], focused_pack
                        else:
                            item, origin = originals[turn["text"]], previous
                        copyfile(origin / item["file"], temporary / (key + ".wav"))
                        entries[key] = item | {"file": key + ".wav"}
                write_json(temporary / "manifest.json", source | {"entries": entries}, exclusive=True)
            else:
                generate(catalog, temporary, espeak, "en-in", settings.ffmpeg_path, wsl, smooth=True)
            verify(catalog, temporary)
            temporary.rename(pack)
    verify(catalog, pack)
    return pack


def proposal(settings: Settings, pack: Path, *, focused: bool = False, gates: bool = False,
             openings: bool = False, phase14: bool = False, phase15: bool = False, final: bool = False,
             phase20: bool = False, contact: bool = False, reliability: bool = False,
             resume_timings: list[dict] | None = None) -> dict:
    phase14 = phase14 or phase15  # Phase 1.5 reuses the exact Phase 1.4 audio pack and scenario.
    final = final or phase20
    hard_seconds = 150 if gates or openings or phase14 else 210 if focused or contact or reliability else 630
    if (settings.sana_live_enabled or settings.cascade_opening_context_enabled
            or not settings.deepgram_stt_configured() or not settings.gemini_api_key
            or not settings.recording_enabled or settings.gemini_model != "gemini-3.5-flash"
            or settings.gemini_thinking()[0] != "minimal" or settings.sana_tts_english_model != "flux-rohan-en"
            or settings.sana_hard_duration_seconds < hard_seconds):
        raise ValueError("The guarded Sana baseline requires current Deepgram India, Rohan, Gemini minimal thinking, and recording configuration.")
    catalog, _, _ = benchmark_scope(focused=focused, gates=gates, openings=openings, phase14=phase14,
                                    final=final, contact=contact, reliability=reliability)
    manifest = verify(catalog, pack)
    config = snapshot(settings, PROJECT)
    config["stt"] = Recognition("indian_english", settings.stt_default_vocabulary).public(settings)
    config["tts"] = {key: value for key, value in config["tts"].items() if key not in {"en", "ta"}}
    config["tts"]["en"] = settings.sana_tts_english_model
    config["default_system_instructions"] = {"sana": SANA_SYSTEM_PROMPT}
    config["maximum_call_s"] = hard_seconds
    config["sana_organization"] = settings.sana_organization
    config["role_topics"] = {case["id"]: settings.sana_roles.get(case["interview"]["role"], case["role_topics"]) for case in catalog}
    config["sana_live_enabled"] = settings.sana_live_enabled
    config["cascade_opening_context_enabled"] = settings.cascade_opening_context_enabled
    paths = [*config["source_sha256"], "backend/app/voice/interview.py", "backend/app/voice/opening_guard.py",
             "backend/app/voice/sana_vad.py", "backend/app/voice/history.py",
             "backend/app/api/interviews.py", "benchmarks/voice_lab/lab.py", "benchmarks/voice_lab/engines.py"]
    for directory, files in {
        "voice_lab": ("sana_audit.py", "sana_corpus.py", "sana_adaptive.py", "sana_audit_report.py", "simulator/__init__.py"),
        "layer_audit": ("local.py", "execute.py", "trace.py", "voice43.py", "voice43_connectivity.py", "analysis.py", "report.py"),
        "voice_baseline/simulator": ("fixtures.py", "runner.py", "media.py", "planning.py", "probe.py", "scoring.py"),
    }.items():
        paths.extend(f"benchmarks/{directory}/{filename}" for filename in files)
    output_limit = settings.gemini_max_output_tokens * 2
    legs = []
    if manifest.get("source") != "locally synthesized speech":
        raise ValueError("The approved benchmark uses locally synthesized caller fixtures.")
    for case in catalog:
        if case.get("first_question_only"):
            application = case["interview"]
            topics = config["role_topics"][case["id"]]
            matched = next((topic for topic in topics if has_topic(topic, application["resume_text"])
                            and has_topic(topic, application["job_description"])), None)
            if not matched:
                raise ValueError(f"{case['id']} requires a topic shared by the résumé and job description.")
            case["opening_topic"] = matched
            seconds, requests, fixture_details = case["limit_seconds"], 0, {}
        elif gates or phase14:
            seconds = case["limit_seconds"]
            requests = 6 if case["interruptions"] else 3
            fixture_details = {}
        else:
            clip = manifest["entries"][fixture_key(case["id"], 3)]
            if not 30 <= clip["samples"] / RATE <= 60:
                raise ValueError(f"{case['id']} long answer must be 30–60 seconds.")
            seconds, requests = (205, 12) if contact or reliability else (215, 12) if focused else (635, 36)
            fixture_details = {"long_answer_fixture_seconds": round(clip["samples"] / RATE, 2)}
        upper = {"stt_minute": (seconds + 18) / 60, "tts_character": 1050 if reliability and not requests else 920 if openings else 1200 + 480 * requests,
                 "gemini_input_token": INPUT_LIMIT * requests, "gemini_output_token": output_limit * requests}
        legs.append({"id": case["id"] + "--sana", "case": case["id"], "arm": "sana", "kind": "conversation",
                     "seconds": seconds, "network": case["network"], "request_limit": requests, "limits": upper,
                     "estimated_upper_usd": str(cost(upper).quantize(Decimal(".01"), rounding=ROUND_UP)),
                     **fixture_details})
    totals = {key: sum(Decimal(str(leg["limits"][key])) for leg in legs) for key in PRICES}
    typical = ({"stt_minute": 9, "tts_character": 6000, "gemini_input_token": 3 * 6 * 5000,
                "gemini_output_token": 3 * 6 * 350} if focused else
               {"stt_minute": 30, "tts_character": 18_000, "gemini_input_token": 3 * 25 * 7000,
                "gemini_output_token": 3 * 25 * 350})
    if openings:
        typical = {"stt_minute": 2, "tts_character": 1200}
    elif phase14:
        typical = {"stt_minute": 2, "tts_character": 1400, "gemini_input_token": 15_000, "gemini_output_token": 1050}
    elif gates:
        typical = {"stt_minute": 2.3, "tts_character": 2100, "gemini_input_token": 5 * 5000,
                   "gemini_output_token": 5 * 350}
    elif contact or reliability:
        typical = {"stt_minute": 3, "tts_character": 2000, "gemini_input_token": 40000, "gemini_output_token": 2500}
        if reliability:
            typical["stt_minute"] += 1
            typical["tts_character"] += 700
    stage = (PHASE15_STAGE if phase15 else PHASE14_STAGE if phase14 else OPENING_STAGE if openings else "Sana Phase 1.2 gate validation" if gates else
             "Sana Phase 1.1 focused" if focused else "Sana comprehensive")
    baseline = ("617834b3a1621090" if phase15 else "74acf8299b495144" if phase14 else "4cf9e71ecbafa821" if openings else
                "11eafbefb69a4db8" if gates else "58af8846263cc781" if focused else "offline-interview-regressions")
    plan = {"stage": stage, "compares_to": baseline,
            "pack": pack.name, "cases": catalog, "phases": legs, "seed": 6103, "config": config,
            "arms": [{"id": "sana", "candidate": False, "model": settings.gemini_model, "thinking": "minimal",
                      "served_model": "gemini-3.6-flash"}],
            "estimated_upper_usd": str(cost(totals).quantize(Decimal(".01"), rounding=ROUND_UP)),
            "estimated_typical_usd": str(cost(typical).quantize(Decimal(".01"), rounding=ROUND_UP)),
            "typical_usage_assumptions": typical, "usage_ceiling": {key: str(value) for key, value in totals.items()},
            "maximum_runtime_seconds": sum(leg["seconds"] + 18 for leg in legs) + 45,
            "pricing_usd": PRICES, "rate_sources": SOURCES,
            "review_gate": (PHASE14_REVIEW if phase14 else OPENING_REVIEW if openings else
                            GATE_REVIEW if gates else FOCUSED_REVIEW if focused else REVIEW),
            "output_limit_per_request": output_limit,
            "source_sha256": {path: digest(PROJECT / path) for path in paths},
            "fixture_manifest_sha256": digest(pack / "manifest.json"),
            "fixture_count": len(manifest["entries"]), "fixture_origin": "Synthetic Indian English from local eSpeak",
            "fixture_hashes": {key: item["sha256"] for key, item in manifest["entries"].items()},
            "pstn_calls": 0, "automatic_retries": 0, "connectivity_preflight": True, "historical_audio": False}
    if phase15 or final or contact or reliability:
        plan["arms"][0]["sana_fast_playback_interruption"] = True
        plan["source_sha256"]["backend/app/config.py"] = digest(PROJECT / "backend/app/config.py")
    if phase15:
        plan["review_gate"] = [*plan["review_gate"],
            "Keep the original buffered delays and the exact two interruption fixtures.",
            "Measure capture, inbound delivery, VAD, cancellation, clear write, peer receipt and simulated audible stop separately."]
    if final:
        plan["stage"] = FINAL_STAGE
        plan["compares_to"] = ["58af8846263cc781", "74acf8299b495144", "c47dead57a4efa01"]
        plan["focused_text_evidence"] = "682f131128593fa8"
        for name in ("interview_reply.py", "performance.py"):
            path = f"backend/app/voice/{name}"
            plan["source_sha256"][path] = digest(PROJECT / path)
        plan["review_gate"] = [*plan["review_gate"],
            "Require the AI/ML session's explicit recruitment-contact question to reach the interview and receive an application-owned answer.",
            "Require zero unsupported recruitment commitments in actual Flux input and acknowledged playback. Keep raw Gemini output separate.",
            "Verify Backend identity, participation recovery, separate recording consent and both intended interruption probes on the buffered profile.",
            "Compare equivalent prompts and mark timing differences caused by the corrected simulator capture clock."]
    if phase20 or contact:
        from benchmarks.voice_lab.sana_resume_fixtures import ingest_resumes

        options = {"pack_name": CONTACT_RESUME_PACK, "confirm_contacts": True} if contact else {}
        plan["resume_fixtures"], timings = ingest_resumes(catalog, **options)
        if resume_timings is not None:
            resume_timings.extend(timings)
        if phase20:
            plan["stage"] = RESUME_STAGE
            plan["compares_to"].append("c795e8fc6ae637f2")
        for path in ("backend/app/api/interviews.py", "backend/app/services/resume_extraction.py",
                     "backend/requirements.txt", "benchmarks/voice_lab/sana_resume_fixtures.py"):
            plan["source_sha256"][path] = digest(PROJECT / path)
        input_gate = ("Require the byte-verified synthetic PDF to match its candidate reference before provider execution."
                      if contact else "Require byte-verified PDF, DOCX and pasted resumes to match their equivalent candidate reference before provider execution.")
        plan["review_gate"] = [*plan["review_gate"], input_gate,
            "Verify the actual Gemini request contains the full reviewed resume as untrusted evidence and the separate verified candidate identity.",
            "Require relevant personalized questions, distinguish resume claims from candidate evidence, and inspect corrections in the transcript-backed report.",
            "Compare extraction and context processing offline. Attribute measured provider latency only to comparable turns; retain raw Gemini, actual Flux input and stereo simulated playback."]
    if contact:
        plan["stage"] = CONTACT_STAGE
        plan["compares_to"] = ["e7aebbe1f15e31c1", "c47dead57a4efa01"]
        for name in ("phone.py", "resume_contacts.py"):
            path = f"backend/app/services/{name}"
            plan["source_sha256"][path] = digest(PROJECT / path)
        plan["review_gate"] += [
            "Require local extraction to match the synthetic identity and destination and record operator confirmation.",
            "Use only the fictional resume and recorded fictional answers. Exclude user samples, contact values or extracts from those samples, and Gemini-assisted contact ranking.",
            "Assess grounded service design and retrieval follow-ups against the candidate answer and AI Engineer brief.",
            "Require the recruitment probe to receive a safe application-owned response and both scheduled interruptions to recover with zero stale playback.",
            "Inspect recording consent, closing, report evidence and actual Flux input. Mark unreached stimuli unverified.",
        ]
    if reliability:
        from benchmarks.voice_lab.sana_resume_fixtures import ingest_resumes

        plan["stage"] = RELIABILITY_STAGE
        plan["compares_to"] = ["e7aebbe1f15e31c1", "165f40e657ab8355"]
        plan["resume_fixtures"], timings = ingest_resumes(catalog, pack_name=RELIABILITY_RESUME_PACK)
        if resume_timings is not None:
            resume_timings.extend(timings)
        plan["source_sha256"].update({path: digest(PROJECT / path) for path in (
            "backend/app/services/resume_extraction.py", "backend/app/services/resume_contacts.py",
            "backend/app/voice/interview_reply.py", "backend/app/voice/performance.py", "benchmarks/voice_lab/sana_resume_fixtures.py",
        )})
        plan["model_retry_policy"] = "At most one metered Gemini retry on a first-token timeout before text, with a 3-second retry deadline."
        plan["automatic_retries"] = 1
        for leg in legs:
            leg["allow_sana_first_token_retry"] = leg["request_limit"] > 0
        plan["review_gate"] = [
            "Replay the original synthetic DOCX identity and participation clips, including the standalone Yes if clarification plays. Use a longer distinct affirmative only after a confirmed missed-speech reprompt.",
            "Keep identity, participation and recording authorization separate. Stop the DOCX session after the first grounded question plays.",
            "Reuse the buffered AI Engineer fixtures and reviewed synthetic PDF. Check both interruption stops, recognition, recovery and zero stale or duplicate playback.",
            "Require the callback probe to play only a verified application reply. Check a fresh mixed onboarding and technical question for a neutral process reply and a useful technical answer. Review actual Flux input and compare matched response times.",
            "Review candidate evidence against resume claims, one-question follow-ups and JD gap prioritization. Leave full ten-minute coverage and voice naturalness pending their own review.",
            "Report median and P95 from candidate speech end to playback against 1.5 and 2.5 seconds. Measure clear-to-audible-stop separately. Report unreached stimuli as unverified.",
        ]
    plan["id"] = text_request_digest(plan)[:16]
    return plan


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fixtures = commands.add_parser("prepare")
    fixtures.add_argument("--espeak", default="espeak-ng")
    fixtures.add_argument("--wsl-espeak-root")
    planning = commands.add_parser("plan")
    approved = commands.add_parser("run")
    approved.add_argument("--approve", required=True)
    approved.add_argument("--max-usd", required=True)
    for command in (fixtures, planning, approved):
        scope = command.add_mutually_exclusive_group()
        scope.add_argument("--focused", action="store_true")
        scope.add_argument("--gates", action="store_true")
        scope.add_argument("--openings", action="store_true")
        scope.add_argument("--phase14", action="store_true")
        scope.add_argument("--phase15", action="store_true")
        scope.add_argument("--final-validation", action="store_true")
        scope.add_argument("--phase20", action="store_true")
        scope.add_argument("--contact-validation", action="store_true")
        scope.add_argument("--reliability-validation", action="store_true")
    commands.add_parser("report").add_argument("run_id")
    args = parser.parse_args()
    try:
        if args.command == "report":
            from benchmarks.voice_lab.sana_audit_report import render

            folder = read_run(args.run_id)
            print(render(folder, read_json(folder / "plan.json")))
            return 0
        settings = Settings()
        scope = {"focused": args.focused, "gates": args.gates, "openings": args.openings,
                 "phase14": args.phase14 or args.phase15, "final": args.final_validation or args.phase20,
                 "contact": args.contact_validation, "reliability": args.reliability_validation}
        if args.command == "prepare":
            print(prepare(settings, args.espeak, args.wsl_espeak_root, **scope))
            if args.phase20 or args.contact_validation or args.reliability_validation:
                from benchmarks.voice_lab.sana_resume_fixtures import prepare_resumes

                options = ({"pack_name": RELIABILITY_RESUME_PACK} if args.reliability_validation else
                           {"pack_name": CONTACT_RESUME_PACK} if args.contact_validation else {})
                print(prepare_resumes(benchmark_scope(**scope)[0], **options))
            return 0
        from benchmarks.voice_lab.sana_audit_report import render

        pack = PRIVATE / benchmark_scope(**scope)[1]
        if pack.resolve() != pack:
            raise ValueError("The synthetic fixture pack must stay inside the audit workspace.")
        resume_timings = []
        plan = proposal(settings, pack, **scope, phase15=args.phase15, phase20=args.phase20, resume_timings=resume_timings)
        kind = ("sana-targeted-interview-reliability" if args.reliability_validation else "sana-contact-validation" if args.contact_validation else "sana-phase20-comprehensive" if args.phase20 else "sana-final-comprehensive" if args.final_validation else "sana-phase15-buffered" if args.phase15 else "sana-phase14-buffered" if args.phase14 else "sana-integrated-opening" if args.openings else
                "sana-gate-validation" if args.gates else
                "sana-reliability" if args.focused else "sana-comprehensive")
        review = private_root() / f"{kind}-{plan['id']}"
        frozen = review / "plan.json"
        if args.command == "plan":
            review.mkdir(exist_ok=True)
            if not frozen.exists():
                write_json(frozen, plan, exclusive=True)
            if resume_timings and not (review / "resume-preflight.json").exists():
                write_json(review / "resume-preflight.json", resume_timings, exclusive=True)
            print(render(review, plan))
            print(f"Plan {plan['id']} · {len(plan['phases'])} sessions · US${plan['estimated_upper_usd']} ceiling")
            return 0
        limit = check_approval(plan, args.approve, args.max_usd, historical=False)
        if text_request_digest(read_json(frozen)) != text_request_digest(plan):
            raise ValueError("The approved plan no longer matches the sources, fixtures, or baseline settings.")
        with run_lock():
            receipt = private_root() / f"{plan['id']}.approval-claimed.json"
            if receipt.exists():
                raise ValueError("Approval already claimed. Inspect the saved run before requesting any new execution.")
            folder = create_run(f"{kind}-{run_stamp()}-{uuid4().hex[:6]}")
            write_json(receipt, {"run": folder.name, "usd": str(limit)}, exclusive=True)
            if resume_timings:
                write_json(folder / "resume-preflight.json", resume_timings, exclusive=True)
            result = asyncio.run(execute_plan(settings, plan, limit, folder, pack))
        print(render(folder, plan))
        return int(result["status"] != "awaiting_review")
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
