# AiraLexo Phase 2

Basic Telephone Test still places one allowlisted Plivo call using the sample answer URL. AI Conversation mode shares the Phase 1 authorization, rate limits, and idempotency guard. Each request reserves a single conversation and creates its own signed callback URLs.

## Authorized Recipients

Open **AI Conversation**, sign in, and use **Authorized Recipients** to add or remove Indian mobile numbers. Confirm that each recipient agreed to receive test calls before adding them. **Use for call** fills in the number. Use **Document prior consent** only when the recipient has separately given permission to save both audio and transcripts. Enter the reference for that record and confirm the attestation.

Both call modes check the same recipient registry. It defaults to `backend/.authorized-recipients/recipients.sqlite3`. The first use imports valid Indian E.164 numbers from `TEST_CALL_ALLOWLIST`. Later changes are saved in the registry. Removing a number prevents future calls, and existing opt-outs continue to block calls.

Plivo trial accounts require recipients to be verified as Sandbox Numbers. Indian calls must follow Plivo’s India calling requirements and applicable consent rules. [Plivo trial instructions](https://www.plivo.com/docs/voice/use-cases/click-to-call) · [Plivo India calling requirements](https://docs.plivo.com/docs/voice/concepts/india-calling)

## Architecture

| Component | Implementation |
| --- | --- |
| Plivo | A single Voice REST call request with answer, ring and hangup URLs. The signed answer returns bidirectional Stream XML for 8 kHz G.711 μ-law. Signed callbacks and a matching call UUID authenticate each one-use stream. |
| Pipecat | `FastAPIWebsocketTransport`, `PlivoFrameSerializer`, `PipelineWorker`, Silero VAD and Pipecat turn management. Interruptions cancel queued work and issue Plivo `clearAudio`. `playedStream` checkpoints confirm assistant transcript entries. |
| Deepgram STT | `DeepgramSTTService` uses Nova-3 multilingual in India. Pipecat converts μ-law to mono PCM. Final text feeds model context and interim text appears separately. |
| Gemini | `GoogleLLMService` streams with a fresh `LLMContext` per call. Operator preflight generates a short test response. Post-call extraction uses a JSON schema and an authorized transcript. |
| Deepgram TTS | A Pipecat adapter streams 8 kHz mono PCM from India `/v2/speak`. It selects Meena for English and Kavya for Tamil script, including mixed-script Tanglish. The Plivo serializer encodes outbound audio as G.711 μ-law. |
| Recording | Pipecat `AudioBufferProcessor` synchronizes incoming and transmitted 8 kHz stereo PCM. FFmpeg encodes 96 kbps MP3 after the call, and ffprobe validates it before the dashboard offers playback or download. |

[Plivo Calls](https://www.plivo.com/docs/voice/api/calls) · [Stream XML](https://www.plivo.com/docs/voice/xml/audio-streaming) · [Media events](https://www.plivo.com/docs/voice-agents/audio-streaming/concepts/audio-streaming-reference) · [V3 signatures](https://www.plivo.com/docs/voice/concepts/signature-validation) · [Pipecat FastAPI transport](https://docs.pipecat.ai/api-reference/server/services/transport/fastapi-websocket) · [Plivo serializer](https://docs.pipecat.ai/api-reference/server/services/serializers/plivo) · [AudioBufferProcessor](https://docs.pipecat.ai/api-reference/server/utilities/audio/audio-buffer-processor) · [Deepgram multilingual](https://developers.deepgram.com/docs/models-languages-overview) · [Gemini model lookup](https://ai.google.dev/api/models) · [Flux TTS voices](https://developers.deepgram.com/docs/flux-tts/voices)

## Windows setup

Use Python 3.11+ and a Vite-compatible Node version. In separate PowerShell terminals:

```powershell
Set-Location D:\Ai_Calling\backend
python -m venv .venv-phase2
uv pip install --python .\.venv-phase2\Scripts\python.exe -r requirements-dev.txt
.\.venv-phase2\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Use the existing `.venv-phase2` directly when it already contains the dependencies. Stop the previous backend before binding port 8000, and use one worker. Restart after changing `.env`. If `uv` is unavailable, run `.\.venv-phase2\Scripts\python.exe -m pip install -r requirements-dev.txt`.

```powershell
Set-Location D:\Ai_Calling\frontend
npm ci
npm run dev
```

Open [the local dashboard](http://localhost:5173/). For automated checks, run `.\.venv-phase2\Scripts\python.exe -m pytest -q` from `backend`, and `npm run build` and `npm run lint` from `frontend`.

Direct dependencies are Pipecat 1.18.0, Plivo 4.63.1 for signature validation, FastAPI 0.166.0, Uvicorn 0.56.0, HTTPX 0.29.0 and pydantic-settings 2.16.4. Development uses pytest 9.2.0.
The installed provider libraries include Deepgram SDK 7.22.0 and Google Gen AI 3.8.0. The Flux adapter uses `websockets` 17.4.

Verify the encoders with `ffmpeg -version` and `ffprobe -version`. If either is missing, run `winget install --id Gyan.FFmpeg --exact` and open a new terminal, or set `FFMPEG_PATH` and `FFPROBE_PATH` to the executable paths. The application retains a stereo WAV if MP3 encoding fails.

## Environment and public access

Keep the operator token in the private `backend/.env` and enter it once in **AI Conversation**. Use the same dashboard hostname when reopening the browser. The backend uses a host-only `Secure`, `HttpOnly`, `SameSite=Strict` cookie for dashboard access. Log out to revoke the current session. Changing the operator token and restarting the backend revokes all sessions.

| Settings | Purpose |
| --- | --- |
| `PUBLIC_BASE_URL`, `PUBLIC_WS_URL`, `MEDIA_ROUTING_APPROVED`, `AI_CONVERSATION_ENABLED` | Public HTTPS and WSS origins, deployment approval, and AI-mode enablement. |
| `CONVERSATION_OPERATOR_TOKEN` | Dashboard login token of at least 32 random characters. |
| `CONVERSATION_SESSION_DAYS` | Absolute session lifetime of 1–30 days, with a 7-day default. |
| `CONVERSATION_SESSION_DB` | Optional private SQLite path. The default is `backend/.operator-sessions/sessions.sqlite3`, excluded from Git. Keep its directory private and outside the public proxy. |
| `DEEPGRAM_API_KEY`, `DEEPGRAM_MODEL`, `DEEPGRAM_WS_URL` | One key for STT and TTS. Use Nova-3 multilingual on `wss://api.in.deepgram.com/v1/listen`. |
| `GEMINI_MODEL`, `GEMINI_TEMPERATURE`, `GEMINI_MAX_OUTPUT_TOKENS` | An account-verified Flash model and response settings. A read-only account check advertised `gemini-3.5-flash` with `generateContent`. |
| `DEEPGRAM_TTS_ENGLISH_MODEL`, `DEEPGRAM_TTS_TAMIL_MODEL` | Flux voices served by India `/v2/speak`. Defaults are `flux-meena-en` and `flux-kavya-ta`. |
| `MAX_CALL_DURATION_SECONDS`, `SILENCE_CHECK_SECONDS`, `SILENCE_HANGUP_SECONDS` | Default 180-second maximum, 10-second silence prompt, and 25-second cutoff. |
| `RECORDING_ENABLED`, `TRANSCRIPT_RETENTION_ENABLED`, `RECORDINGS_DIR`, `RECORDING_RETENTION_DAYS`, `FFMPEG_PATH`, `FFPROBE_PATH` | Audio and transcript controls, storage, retention, and encoder paths. Requesting audio also requests permission to retain a transcript. |

Point an approved HTTPS/WSS tunnel at a local reverse proxy. Preserve the external path, method, body, V3 signature headers, and WebSocket upgrade. Keep the frontend and operator API on loopback. This example listens on port 8080 and forwards the public Plivo routes to port 8000:

```caddyfile
http://127.0.0.1:8080 {
    @callbacks {
        method POST
        path_regexp callback ^/api/telephony/plivo/(answer|ring|hangup|stream-status)/[0-9a-f-]{36}$
    }
    @stream {
        method GET
        header Upgrade websocket
        path_regexp plivows ^/ws/telephony/plivo/[0-9a-f-]{36}$
    }
    handle @callbacks {
        reverse_proxy 127.0.0.1:8000
    }
    handle @stream {
        reverse_proxy 127.0.0.1:8000
    }
    handle {
        respond 404
    }
}
```

Set the two URLs to the exact public origins, for example `https://voice.example.in` and `wss://voice.example.in`. Confirm that unsigned public callbacks reject requests and that public `/api/operator/session`, `/api/conversations`, and `/docs` return 404.

## India routing and manual acceptance

Confirm the Plivo media route, tunnel ingress, provider processing and storage locations, and applicable recording and transcript terms before enabling a new deployment. Both Deepgram services use its India endpoint. Gemini processing follows the terms of the configured Gemini service. [Plivo India calling](https://www.plivo.com/docs/voice/concepts/india-calling) · [Plivo callback regions](https://www.plivo.com/docs/voice/concepts/callback-configurations) · [Deepgram data locations](https://developers.deepgram.com/trust-security/your-data) · [Gemini service terms](https://ai.google.dev/gemini-api/terms)

For a configured deployment, follow these steps.

1. Configure the public origins, separate operator token, approved provider endpoints and verified Gemini model in the private file. Enable live calling and conversation mode deliberately, then restart the backend with `.venv-phase2`.
2. Open the local dashboard, switch to **AI Conversation**, and unlock it if prompted. Choose **Test voice providers** if the backend has no successful readiness result. This check synthesizes English and Tamil, transcribes synthetic audio, and generates a Gemini response using normal provider quota. Refreshing the dashboard restores your session and reads cached results. For a basic regression, use **Basic Telephone Test** with the same authorized number.
3. Select an authorized recipient and a start language. The dashboard defaults to **Automatic with documented prior consent** when the selected recipient has a consent record and **Recording disabled** otherwise. You can change the mode before confirming the recipient expects the call. Click **Place AI conversation call** once.
4. Answer and let the opening notice finish. With verbal consent, say “Yes, you can record” or “No, thank you.” The app also recognizes explicit Tamil and Tanglish answers. Aira continues without saving if consent is unclear or absent. With documented prior consent, recording starts after the notice plays. Try a follow-up question and interrupt a later reply. Say “Stop recording” to test withdrawal. Test call opt-out last because it suppresses future calls.
5. In **Call history**, load the recording and listen for both channels. Download the MP3 and transcripts and compare them with the actual conversation. Compare the call events against the handset and Plivo console.

## Recordings and limits

New calls use the private, Git-ignored folder `backend/recordings/YYYY-MM-DD/<agent>_YYYY-MM-DD_HH-MM-SS_IST_<conversation-id>/`, based on the request time in India. With recording consent, the MP3 or WAV fallback uses a name such as `Aira_2026-12-10_18-36-26_IST.mp3`. The folder also holds `metadata.json` and any authorized transcripts. Call history continues to open recordings saved in the earlier UUID-only folders. Disabled, declined, unclear, or unconfirmed consent leaves only non-dialogue call metadata. A recognized withdrawal stops capture and discards that call’s unfinished audio and transcript so speech recognized late cannot be kept. It also clears documented prior recording consent for that recipient. History access and call finalization enforce retention. Authorized deletion uses `DELETE /api/conversations/<conversation-id>`. The separate opt-out registry survives artifact deletion.

The recording includes incoming phone audio and the outbound track transmitted to Plivo. The transmitted track can include audio cleared before handset playback. Assistant transcript entries require a Plivo playback acknowledgement, so a hangup or interruption can leave a partial utterance out of the transcript. Provider charges remain unset where unverified. Latency and usage metrics appear when observed.

Local pipeline testing can use synthetic audio with simulated Plivo playback. Check handset playback, conversation quality, interruption timing, Tanglish pronunciation, and both tracks of a live MP3 during manual acceptance.

## Implementation files

- Backend additions: `app/api/conversations.py` and `app/voice/{pipeline,session,controls,storage,webhooks,extraction}.py`.
- Backend updates: `app/{config,main}.py`, `app/api/routes.py`, `app/services/call_service.py`, `app/telephony/{base,plivo_provider}.py`, `requirements.txt`, and `.env.example`.
- Frontend additions: `src/components/ConversationPanel.tsx` and `src/lib/conversations.ts`. The mode selector lives in `src/App.tsx` and the header in `src/components/AppHeader.tsx`.
- Verification and setup: `backend/tests/test_conversations.py`, `.gitignore`, `AGENTS.md`, and the Phase 2 links in `README.md`.
