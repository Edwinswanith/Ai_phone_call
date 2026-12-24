# Mira Phase 4 · Local live-provider checkpoint

## Start in mock mode

Use two PowerShell windows. These commands use the existing workspace Python environment.

```powershell
Set-Location 'D:\Ai_Calling\github-main\backend'
$env:APP_ENV = 'development'
$env:LIVE_CALLS_ENABLED = 'false'
$env:MIRA_LIVE_PROVIDERS_ENABLED = 'false'
..\..\backend\.venv-phase2\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

```powershell
Set-Location 'D:\Ai_Calling\github-main\frontend'
npm run dev -- --host 127.0.0.1
```

Open [Mira Voice Testing](http://127.0.0.1:5173/?view=mira-voice) and sign in with the existing operator token. Each provider starts in **Mock**. Use **Send mock speech** for text fixtures, or **Queue for microphone** to test the worklet and local VAD. Both modes use fictional data.

## Activation after separate approval

1. Stop the local test backend. Set `$env:MIRA_LIVE_PROVIDERS_ENABLED = 'true'` in the backend window and run the same Uvicorn command. Keep telephone calling disabled with `LIVE_CALLS_ENABLED=false`.
2. Open or reload Mira Voice Testing. Select **Live** for one provider and leave the other two on **Mock**. Mark **Activate the selected live providers for this fictional test** and start. Voice and provider choices are fixed for that session.
3. With live STT, click **Enable microphone** and speak. With mock STT, use the fixture controls. Live TTS can synthesize the greeting immediately, and live Gemini starts when an eligible utterance reaches the planner. Verification codes always go into the separate demo verification form.
4. Test the fully live combination only after the independent layers pass. End the session and turn the backend live flag back to false after evaluation.

The WebSocket requires a local authenticated operator, an allowed origin, the server flag, per-session activation, and configured credentials for each live layer. A live session is capped at three minutes, 20 Gemini requests, and 6,000 TTS input characters. These caps apply per session. The page estimates usage and labels partial estimates for incomplete or unpriced Gemini responses. Actual billing may include rounding, taxes, or account-specific rates.

## Provider behavior

| Layer | Integration |
|---|---|
| Speech recognition | Nova-3, `en-IN`, 8 kHz mono mu-law over the existing India endpoint. Fictional doctor names are keyterms with usage redaction. Browser echo cancellation and noise suppression feed the same local Silero turn detector. Provider word offsets, confidence, final coverage and local speech boundaries inform turn completion. A recognition failure requires restarting the session. |
| Gemini | The existing configured Flash model runs through Google's async streaming SDK. Mira sends validated function declarations and bounded context, receives tool calls, and renders the responses from database facts. Gemini cannot authorize a write. |
| Speech synthesis | The shared regional Deepgram Flux client streams linear PCM. The browser schedules chunks and reports playback start, first voiced marker and completion. Interruptions stop browser playback and cancel the provider stream. Failed or incomplete synthesis cannot acknowledge a readback. |

**Voices** — Meena (`flux-meena-en`) is the initial choice. Priya (`flux-priya-en`) is the comparison voice. Both are listed as female Indian English. Their suitability for the fictional clinic and pronunciation of its doctor names require listening tests. [Deepgram voice catalog](https://developers.deepgram.com/docs/flux-tts/voices)

The existing `GEMINI_MODEL=gemini-3.5-flash` setting was kept. Google documents that the alias is routed to 3.6 Flash. The app uses the published Flash rate for that alias and does not switch provider models itself. [Google model documentation](https://ai.google.dev/gemini-api/docs/models/gemini-3.5-flash) · [Gemini pricing](https://ai.google.dev/gemini-api/docs/pricing#gemini-3.6-flash)

## Evaluation and measurement

Use the [20 labelled read-aloud cases](benchmarks/voice_lab/mira_phase4_holdout.json). Record actual fictional utterances only during approved evaluation. Supply multiple speakers, include pauses and background noise on selected cases, and log the demo database state before and after each case. Count any wrong, early, or duplicate transaction as a failure. Do not enter actual patient data.

1. Run STT-only and compare the provider final against separately transcribed audio. Report word error rate, correct doctor/date/time/negation fields, and revision or segmentation failures.
2. Run Gemini-only with the reference transcript. Compare expected intent and tool calls, then verify any result against SQLite. This isolates semantic handling from STT.
3. Run TTS-only with matching text for Meena and Priya. Check name and time pronunciation, responsiveness, clear acknowledgment, and stale audio after interruption.
4. For the full combination, collect the dashboard timings. Report sample counts, P50, P95, and maximum for each stage. Events include local speech end to final, final to Gemini request, first SDK response part, completed function-call generation, tool execution, first provider PCM packet, first provider packet with voice energy, browser playback onset and clear acknowledgment. The browser uses its audio clock, so these are playback estimates. A microphone loopback measurement is needed for acoustic first-voiced latency.

**Planning estimate for one approved three-minute evaluation** — 180 seconds of Nova-3 at US$0.29/hour, 3,000 Flux input characters at US$0.045/1,000 characters, and 20,000 input plus 4,000 output/thinking tokens on 3.6 Flash at the December 2026 standard rates give about **US$0.18**. This is a sample budget, and the test limits do not make it a billing ceiling. [Deepgram pricing](https://deepgram.com/pricing) · [Gemini pricing](https://ai.google.dev/gemini-api/docs/pricing#gemini-3.6-flash)

## Offline commands

```powershell
Set-Location 'D:\Ai_Calling\github-main\backend'
..\..\backend\.venv-phase2\Scripts\python.exe -m pytest -q tests/test_mira_live_providers.py tests/test_mira_voice.py tests/test_mira_simulation.py
..\..\backend\.venv-phase2\Scripts\python.exe -m pytest -q
Set-Location '..\frontend'
npm run build
npm run lint
```

The simulator retains the fictional transaction audit. It keeps microphone audio and conversational transcripts out of permanent storage. Live account acceptance, accent recognition and provider latency remain at the approval checkpoint.
