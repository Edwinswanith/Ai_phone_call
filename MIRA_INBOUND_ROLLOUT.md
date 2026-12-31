# Mira inbound calling

The inbound route requires `MIRA_INBOUND_ENABLED=true` and `MIRA_INBOUND_ROUTING_APPROVED=true`. Both default to false. Leave them false until Plivo confirms the number and routing, the hospital approves the data flow, and the owner approves live-test spending.

## Choose Mira's phone voice

`MIRA_VOICE_ENGINE` in `backend/.env` selects the voice. The server reads it at startup, so restart it between calls.

| Value | Voice | If it fails |
| --- | --- | --- |
| `gemini` | Callirrhoe on `gemini-3.1-flash-tts-preview`, `en-IN`, subtle Chennai accent | `MIRA_VOICE` speaks until the call ends |
| `elevenlabs` | `MIRA_ELEVENLABS_VOICE_ID` | `MIRA_VOICE` speaks until the call ends |
| `deepgram` | `MIRA_VOICE` | Existing retry, then reception |

```dotenv
MIRA_VOICE_ENGINE=gemini
MIRA_VOICE=flux-priya-en
```

- `gemini` uses the existing `GEMINI_API_KEY`. The `MIRA_GEMINI_TTS_*` settings are separate from `GEMINI_MODEL`, which runs the conversation. Google receives the words that Mira speaks, including names and appointment details, and charges for speech separately.
- If there is no sound within `MIRA_GEMINI_TTS_FIRST_AUDIO_SECONDS` (2.5), or Google refuses the request, Priya says the same words. If the voice stops in the middle of a reply, Mira clears it, does not say it again, and the call goes to reception. An unfinished readback never books, moves or cancels anything.
- `call.json` lists `voice_fallback` under `errors` when the backup voice was used. `conversation.json` has `voice_first_sound_ms` for each reply.
- To go back, set `MIRA_VOICE_ENGINE` to `elevenlabs` or `deepgram` and restart the server between calls.
- `MIRA_GEMINI_TTS_MODEL` can be `gemini-3.1-flash-tts-preview` (default), `gemini-3.8-flash-tts` or `gemini-3.8-flash-lite-tts`. Any other name stops the server at startup. One call uses one model.
- **Google plans to stop the 3.1 model on 30 January 2027.** Every call would then use Priya, so choose a 3.8 model before that date. The 3.8 models get the accent and the feeling in a style field beside the words. Google advises against a permanent accent there, so listen before changing. [Model shutdown dates](https://ai.google.dev/gemini-api/docs/deprecations)
- Blind comparison of the three models, with its price: [benchmarks/mira_voice/README.md](backend/benchmarks/mira_voice/README.md).

## Dashboard integration

- Authenticated `GET /api/mira/hospital/calls` and `GET /api/mira/hospital/calls/{id}` return `channel` as `phone`, `browser`, or `text`. Voice sessions keep `mode: "voice"`. `caller` is masked for phone calls and is `null` when unavailable.
- The signed-in assistance endpoint includes open emergencies and transfer attempts. It includes the full callback number when available. Other call responses keep it masked. A completed Plivo Dial result resolves the transfer entry. A missed transfer can create a callback request for staff.
- **Settings → Call transfers** uses `GET` and versioned `PUT /api/mira/hospital/settings/transfer`. The local reception number seeds the setting until an operator saves it. The MongoDB value takes effect on the next transfer. An operator can turn transfers off without disabling inbound appointments. Changes record the shared operator and timestamp in the settings history.
- When `MIRA_INBOUND_DATABASE` is configured, the hospital appointment, patient, and activity views read that database. Call monitoring also reads browser and text sessions from the configured simulator database. The simulator continues to use its own database.

## Prepare an approved trial

1. Obtain written Plivo confirmation for the exact Indian number, inbound bidirectional Audio Streaming, the hospital data and media route, and transfer to the staffed Indian reception line. Use the existing India-region Nova-3 configuration, verify Gemini and Flux account coverage, and keep provider credentials server-side.
2. Provision a dedicated MongoDB replica-set database with the Mira schema, indexes, doctors, schedules, and slots. For a fictional trial, use the existing Mira fixture initializer against a new, empty, distinctly named database with no SQLite import file. For real patients, have the hospital provision accounts and approved patient records and use dedicated MongoDB credentials and access controls. Phone appointments store the patient name and callback number. To access an existing appointment, the inbound caller number and spoken name must match the booking. The server refuses an unprovisioned inbound database and rejects the simulator database name. The simulator reset never uses the telephone repository.
3. Point the trial tunnel at the dedicated `backend/Caddyfile.mira` listener on loopback port 8081. Set `MIRA_PUBLIC_BASE_URL` and `MIRA_PUBLIC_WS_URL` to that tunnel's HTTPS and WSS origins. A Quick Tunnel URL can change when the tunnel restarts. Only after approval, configure the Plivo application on that number with POST callbacks at `/api/telephony/plivo/mira/answer` and `/api/telephony/plivo/mira/hangup`. The answer XML adds the media URI at `/ws/telephony/plivo/mira/{session_id}` and signed continuation and Dial-result callbacks. The dedicated listener rejects dashboard, operator, simulation, and Arjun routes.
4. Set the receiving number in the backend and save the approved reception destination in the dashboard. Run a signed callback smoke test. Check Mira's reception greeting, its truthful answer if asked whether the line is automated, and the busy message for a second simultaneous caller. If recording is enabled, verify the separate recording notice.
5. With your mobile, ask for an appointment using fictional details and select an offered time. Confirm once after Mira reads back the name, doctor, date and time. Verify the confirmed booking, the phone channel, and the masked number in the dashboard. Repeat separately with a different slot and hang up before agreeing. Verify no new patient or booking. Check transfers and emergency guidance separately under explicit approval.

## Cost and remaining checks

A three-minute domestic call is approximately ₹1.14 for the Plivo inbound leg at the published ₹0.38/minute rate. A transfer adds an outbound leg. Deepgram and Gemini are separate. Confirm the account-specific rates for the selected models and expected usage before the mobile trial. [Plivo India Voice pricing](https://www.plivo.com/voice/pricing/in/) · [Deepgram pricing](https://deepgram.com/pricing) · [Gemini pricing](https://ai.google.dev/gemini-api/docs/pricing)

An inbound number and spoken name can be spoofed or shared. Evaluate stronger patient verification and appropriate privacy, hosting, retention, and staff access controls before real patient use. Current tests use mocked Plivo and provider events. Real voice quality, carrier callback ordering, transfer completion, and costs require the approved mobile trial.
