# Phase 3D voice baseline audit

The offline preflight passed **201 backend tests** and **7 dedicated simulator tests**. The approved five-scenario real-provider smoke test ran on 11 December 2026. One scenario passed the full check, and three finished transport playback. The full benchmark and subjective scorecard remain pending. [Measured smoke-test audit](reports/VOICE_BASELINE_SMOKE_REVIEW.md)

## Existing engine

| Component | Effective configuration |
| --- | --- |
| Transport | Plivo bidirectional WebSocket, G.711 µ-law 8 kHz mono, FastAPI 0.166.0, Pipecat 1.18.0 |
| Recognition | Deepgram SDK 7.22.0, Nova-3, `wss://api.in.deepgram.com/v1/listen` |
| Recognition default | Tanglish/multilingual with `en` and `ta` hints, no vocabulary group, 600 ms Deepgram endpointing, UtteranceEnd omitted |
| Local turn detection | Silero start 160 ms, VAD stop 650 ms, Smart Turn fallback 1.45 s, turn timeout 4.0 s |
| Reasoning | Gemini Developer API, requested model `gemini-3.5-flash`, Pipecat default `minimal` thinking, temperature 0.4, max output 512 tokens |
| Prompt | General Conversation and `baseline-v1` for this baseline. The provider receives the selected policy, language and agent configuration plus verified per-turn application state. The candidate remains available as a separate selection. |
| Synthesis | Deepgram Flux, `flux-meena-en` and `flux-kavya-ta`, `wss://api.in.deepgram.com/v2/speak`, 8 kHz linear PCM |
| Dependencies | Google Gen AI 3.8.0, websockets 17.4, Plivo SDK 4.63.1 |
| Recovery and call limits | 10 s provider timeout, 10 s idle check, 25 s idle hangup, 180 s application call limit |
| Recording | Audio recording enabled and gated by consent. Authorized recording saves both channels and transcripts. The legacy transcript-only flag is off. Production retention is seven days. |

The [configuration snapshot](configuration_snapshot.json) records the exact assembled default instructions for English, Tamil and mixed-language openings, plus provider settings and source hashes. The pass-through collector records the returned model version when Gemini supplies it. The requested model identifier is the configured billing assumption.

Conversation memory is local to each call and capped at 80 messages or 32,000 characters. Confirmed assistant replies go into context, while superseded caller requests remain marked as historical. Earlier audio is invalidated by generation on interruption and Plivo receives an ordered clear. The pipeline waits for matched playback checkpoints before treating a reply as fully played. Inbound audio admission is bounded at 50 frames and the TTS backlog is bounded at roughly two seconds of PCM. The engine uses fixed recovery prompts for missing STT finals, empty model replies, or timeouts before first usable output. Its idle logic prompts once before hanging up. [Voice pipeline](../../backend/app/voice/pipeline.py) · [Playback writer](../../backend/app/voice/playback.py) · [Context history](../../backend/app/voice/history.py)

## Benchmark design and offline evidence

- The reusable suite has **20 core scenarios, 10 extensions and 89 synthetic caller WAVs** totaling about **296 seconds**. It includes the business correction and requirements list, Tamil/Tanglish list change and English recap, fresh and two historical variants of the weather question, and 300, 800 and 1,500 ms interruption schedules. All reference text is outside the model input.
- Windows Heera provides Indian English. Local eSpeak NG 1.51 provides Tamil. Tanglish is assembled from English and Tamil synthesis segments. The fixtures include pace changes, quiet speech, deliberate pauses, deterministic noise and background speech. Their precision supports regression comparison. Natural accent variation and human code-switching still need a separately authorized human corpus.
- The simulator feeds signed connect/start/media/stop frames to the production handler, with independently clocked inbound and outbound paths. It applies latency, jitter, buffering and clear events and returns playback acknowledgements. Offline tests cover invalid signatures, buffered checkpoint ordering and intentionally injected stale audio detection, consent-gated stereo output, two isolated concurrent sessions, API probe behavior, fixture integrity, budget refusal and scoring. The existing backend suite covers provider and pipeline faults and late events.
- The real route uses an isolated synthetic recipient, a synthetic validation secret, and the production consent and recording code. The telephone HTTP transport is locked locally. The post-call extraction request is outside this voice benchmark. A separate production store and the dashboard remain outside the harness.

## Measurement and scoring

Timing uses a monotonic clock. The fixture sample boundaries provide the caller's source speech times. The pipeline supplies detection, model and synthesis milestones, and the simulator records first played audio, clears, and the end of any packet already playing when a clear arrives. If a reply ends before the requested interruption offset, the row records a missed scheduling phase. Negative or missing timing pairs stay unscored and their sample count is visible. Simulator timestamps cannot establish handset or carrier latency.

Speech scoring normalizes with Unicode NFKC and case folding, collapses grouping commas in numbers, retains letters, combining marks and digits, and splits other text on whitespace. WER uses word Levenshtein distance. CER compares space-free Unicode code points. The harness reports pooled counts by language, separate critical-word, number and money checks, tags outside the target languages, and unmatched leading words at the model boundary. Transcript grouping uses Deepgram word timing when available and monotonic receipt timing otherwise. STT segmentation drift can affect alignment. Compare the exact reference, actual STT and model input if a row diverges.

Objective facts use per-case accepted wording. Human review judges exclusivity, factual accuracy, relevance, voice quality and language use, including cases where Aira correctly says that it lacks live weather access. The rubric remains pending for missing observations. Stale playback, session leakage, authorization or recording-consent failure invalidates a weighted result. Run-level diagnostics identify the first available stage with evidence of a failure and link it to the scenario. They leave unsupported causes open.

## Usage and approval

| Stage | Runs | Conservative estimate in USD |
| --- | ---: | ---: |
| Smoke | 5 | 4.04 |
| Core | 20 | 11.35 |
| Extended | 10 | 7.27 |
| Repeated interruptions and timing | 18 | 16.48 |

Estimates use the public regular multilingual Nova-3 streaming rate of **$0.0092 per minute**, Flux at **$0.045 per 1,000 characters**, and Gemini 3.5 Flash standard **$1.50 input / $9.00 output per million tokens**. The preflight uses conservative per-scenario request, text, output, duration and time allowances. At runtime the guard reserves usage locally before provider calls and records metadata for input and output, STT audio and requested TTS characters. Cancelled streams can miss final billing metadata and are estimated separately. These values are usage estimates in USD. Account-specific billing and charges after cancellation require provider billing records. [Deepgram pricing](https://deepgram.com/pricing) · [Gemini Developer API pricing](https://ai.google.dev/gemini-api/docs/pricing)

The [cost plans](reports/VOICE_BASELINE_COST_PLANS.json) list the run-level limits and approval identifiers. The [HTML report](reports/VOICE_BASELINE_REPORT.html), [metrics JSON](reports/VOICE_BASELINE_METRICS.json) and [scenario CSV](reports/VOICE_BASELINE_RESULTS.csv) show the five reviewed smoke results. [Commands and review guide](README.md)
