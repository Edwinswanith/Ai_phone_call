# Voice AI Evaluation Lab

The lab compares the existing Deepgram Nova-3 → Gemini Flash → Deepgram Flux pipeline with Gemini Live native audio. It runs local synthetic media sessions. Engine A exercises the production Pipecat pipeline and signed Plivo WebSocket handler. Its synthetic Plivo transport rejects provider HTTP. Engine B sends 16 kHz PCM to Gemini Live and converts 24 kHz output back to the same 8 kHz G.711 playback path. The native opening notice is a pinned local fixture. Model response timing begins with the customer’s first question.

## Prepare and run

Open **Voice AI Lab** in the React dashboard and sign in with the existing operator session. Select **Compare both engines**, leave the five-scenario preset selected, and click **Estimate provider cost**. The quote shows the exact scenario run count, per-engine estimates and combined upper estimate. Approve that quote and budget before starting. Show progress and stop an active benchmark in the same view. Runs persist across browser refreshes. The server accepts each dashboard quote once and expires unused quotes after 30 minutes.

Use the existing Phase 2 environment from the repository root.

```powershell
.\backend\.venv-phase2\Scripts\python.exe -m benchmarks.voice_lab.run plan --engine compare --stage smoke
```

After approving the new quote, use its ID and a budget at least as large as the total in the output. This command sends synthetic audio to the selected providers and can consume credits.

```powershell
.\backend\.venv-phase2\Scripts\python.exe -m benchmarks.voice_lab.run run --engine compare --stage smoke --approve <plan-id> --max-usd <USD>
```

The five-scenario preset uses the same cases as Phase 3D. The standard preset adds 15 cases. The full preset includes 50. Use `--case` repeatedly for a focused run or `--network jitter` for a separately quoted repeat. Native runs skip the two tests that require observing internal Gemini text generation or separate synthesis. Compare latency across matched cases. Cadence, network delay, and output playback use the same simulated transport for both engines.

## Read the evidence

- `audio_fixtures/manifest.json` pins each verified 8 kHz PCM WAV and notice by SHA-256. English uses Microsoft Heera. Tamil uses eSpeak NG. The regenerated mixed clips use fixed short gaps, peak normalization and tapered joins. Listen before treating Tamil or Tanglish synthetic performance as representative. The current corpus has no authorized human recordings.
- The simulator waits for an acknowledged opening and consent boundary, paces 20 ms media frames, checks fixture delivery, and combines an idle timer that resets on progress with an absolute limit. Trigger windows that fail to open stay visible as inconclusive. Playback acknowledgements and local interruption clears describe the simulated telephone speaker. 
- `--engine cascade --diagnostic stt` measures WER, CER, language tags and available reference facts. `--diagnostic llm --reference-run <id>` reruns the last matched turn with the same context and either reference or recognized text. `--diagnostic tts` uses fixed English, Tamil, or Tanglish reference text. Native input transcription is ancillary evidence and has no STT-stage score.
- Approved artifacts live under run-specific directories in `recordings/`, `transcripts/`, `results/`, `configuration_snapshots/` and `reports/`. The dashboard serves recordings, transcripts and reports through operator authentication. The public Caddy matcher forwards only the existing Plivo routes.
- `scoring_rubric.json` defines the weighted thresholds. Human listening is required for voice quality and other subjective dimensions. Review files use engine keys `cascade` and `native`, with dimension scores from zero to four. Listen to anonymized downloads where practical. Regenerate the comparison with `python -m benchmarks.voice_lab.run report <run-id> --human-review <review.json>` using the Phase 2 interpreter. A critical recording, stale audio or session leakage finding prevents a ranked score.

### Authorized human fixture packs

Use volunteer recordings of the public lab scripts in `scenarios.json`. Document the volunteer’s permission for local retention and processing by the benchmark providers before import. Prepare mono signed 16-bit PCM WAVs at 8 kHz. Name clips by scenario and one-based turn, such as `purpose-01.wav`. Supply all turns for every named scenario. The import writes a separate, local-only pack. Select it in the dashboard and quote its supported scenarios.

```powershell
.\backend\.venv-phase2\Scripts\python.exe -m benchmarks.voice_lab.run import-fixtures human-volunteer-a D:\LabSpeech --case purpose --consent-reference "Local volunteer consent record" --confirm-authorized-public-scripts
```

## Provider access and limits

Gemini model discovery returned HTTP 200 for `gemini-3.8-live` with `bidiGenerateContent`. Gemini Live has passed offline wire-format and two-turn playback tests. A real audio session still needs paid-run approval. The supplied `D:\Ai_Calling\GeminiLive` path was absent, so the adapter follows the official interface. The Gemini Developer API does not establish India-only media processing. Google Cloud documents Mumbai model access and US/EU inference locations for its Cloud offering. [Gemini Live API](https://ai.google.dev/gemini-api/docs/live-guide) · [Gemini 3.8 Live Cloud locations](https://docs.cloud.google.com/gemini/platform/models/gemini/3-8-live)

Google Cloud Application Default Credentials were available. Speech-to-Text V2 returned `403 BILLING_DISABLED` in global, Mumbai and Singapore read-only recognizer checks. Engine C is deferred. The provider inventory in `model_availability.json` records access evidence and pricing references. 

The budget is a conservative local estimate. The worker reserves cascade streaming and per-request costs, reserves the native session allowance before connection, and stops at a limit or critical finding. Account pricing, output already in flight, and provider billing determine the final invoice. [Gemini pricing](https://ai.google.dev/gemini-api/docs/pricing) · [Deepgram pricing](https://deepgram.com/pricing)

## Offline tests

```powershell
$env:PYTHONPATH = "D:\Ai_Calling\backend;D:\Ai_Calling"
.\backend\.venv-phase2\Scripts\python.exe -m pytest -q -p no:cacheprovider benchmarks/voice_baseline/tests benchmarks/voice_lab/tests
```
