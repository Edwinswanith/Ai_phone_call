# Mira Phase 3 · Local voice and Gemini tools

## Run the simulator

Use the [Phase 2 setup](MIRA_PHASE2.md#run-locally) to start FastAPI and Vite on loopback. In PowerShell from the checkout, with the backend virtual environment installed:

```powershell
Set-Location D:\Ai_Calling\github-main\backend
$env:APP_ENV = 'development'
$env:LIVE_CALLS_ENABLED = 'false'
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

In a second PowerShell window:

```powershell
Set-Location D:\Ai_Calling\github-main\frontend
npm run dev -- --host 127.0.0.1
```

Open [Mira voice testing](http://127.0.0.1:5173/?view=mira-voice) and sign in with the existing operator token. Choose **Mock audio** for deterministic playback, or **Local device voice when available** to hear the dialogue through an installed English voice. The page falls back to a tone and the exact displayed dialogue if a local voice is unavailable.

- Start a simulated incoming call. With **Send mock speech**, the text entered is a complete mocked STT result.
- To exercise microphone capture, enable the microphone, type a fixture in **Mock transcript**, select **Queue for microphone**, then speak and pause. Real local voice activity detection releases the fixture; the audio itself stays on the local media path. The interim text is a fixture prefix and the final text is the fixture.
- Verify a fictional patient from the dashboard or say “Verify patient P030” using the mock transcript. Enter the demo inbox code in the verification field.
- Say “Is Dr Ananya Deshmukh available?” then “The first slot, please.” After **Readback delivered**, say “Yes, book it.” Review the saved result and appointment history.
- To test a correction, say “Yes, but make it Saturday” after a readback. Mira drops the original proposal and checks Saturday. Select a new time and confirm its new readback.
- Say “Am I audible?” to test connection recovery, or “simulate provider failure” in an ordinary turn to test Gemini recovery. End the voice call to close the session.

## Architecture and safeguards

The local WebSocket opens an authenticated, voice-bound Mira session. It reuses the existing browser worklet, Pipecat’s G.711 decoder and input frames, and the Silero playback-aware VAD. Separate per-call state coordinates capture IDs, interim and final revisions, a bounded settling window, tool context, pending proposals, and playback IDs. An interruption clears browser audio and rotates any readback it interrupted. A response can confirm a change only if its speech began after the matching readback acknowledgment and the settled response clearly confirms that operation.

`MiraGemini` builds Gemini SDK function declarations from the existing Mira contracts. The simulator injects the local fixture provider through the same SDK request and response types. `gemini_sdk_generator` is the adapter for a future approved Gemini SDK client. The simulator does not construct that client. A response can request a small batch of tool calls. Follow-up turns receive bounded function-result history. Database facts and security-critical readbacks are rendered by the backend, and unbacked model prose never becomes a booking or clinical answer.

Directory search, availability, verification status, verified appointment retrieval, history, appointment proposals, clarification, and simulated transfer are exposed as validated actions. Demo verification initiation can send a code to the simulated inbox. The dedicated verification form handles the code. Booking, rescheduling, cancellation, and existing appointment confirmation remain trusted patient-turn actions and are absent from Gemini’s tool declarations. Phase 2 text endpoints reject voice-session write and readback attempts. New patient registration remains outside this phase because its verification and authorization flow has not been established.

Audio and conversational state are held in memory. SQLite retains the existing fictional appointment history and tool outcome codes. The voice simulator never stores PCM, places a telephone call, records a session, or sends requests to external providers.

## Verification

```powershell
Set-Location D:\Ai_Calling\github-main\backend
.\.venv\Scripts\python.exe -m pytest -q -s tests/test_mira_voice.py tests/test_mira_simulation.py
.\.venv\Scripts\python.exe -m pytest -q
Set-Location ..\frontend
npm run build
npm run lint
```

The focused suite prints P50 and P95 over 15 mock turns and 15 interruption probes. Speech-end to final measures fixture delivery. Final to decision includes the configured 650 ms settling window. The mock first-audio and marker metrics measure event timing. A local voice word-boundary event is reported when the installed voice supports it. These measurements leave live STT accuracy, acoustic first voiced audio, provider latency, and telephone media behavior unverified.

The next phase should validate real streaming STT and synthesis on approved fictional audio, check microphone audio and exact playback acknowledgment end to end, and evaluate the Gemini adapter on an independent holdout before enabling live inbound telephony or real patient workflows.
