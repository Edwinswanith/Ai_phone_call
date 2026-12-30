# Mira: answer real phone calls

For the backend owner (Codex).

## Goal

A patient calls the hospital's number from any phone. Mira answers, talks with them, and books, confirms, reschedules or cancels their appointment. Nobody clicks anything. The call and the appointment then appear on the hospital dashboard.

## Keep the call simple

The owner wants the shortest call that works. A normal booking is:

1. "Hello, this is Mira, the hospital's AI assistant. How can I help?"
2. The patient says what they need. Mira picks the matching department or doctor and offers two or three open times.
3. The patient picks one. Mira asks for their name.
4. Mira reads back the name, doctor, date and time. The patient says yes.
5. The slot is filled, Mira says so, and the call ends.

Ask one short question at a time. Do not ask for anything the patient has already said. No codes, no keypad menus, and no date of birth.

## What exists today

- Mira's conversation, tools and MongoDB transactions work, but only through `/api/mira/simulation`, which is limited to localhost and an operator sign-in.
- Mira's voice session (`voice/mira_voice.py`) takes browser microphone audio, not telephone audio.
- Plivo is used only for outbound calls. Its public callbacks expect a session that an outbound call has already reserved.
- Patient verification uses a simulated inbox. Patient records have no phone number.
- `transfer_to_receptionist` records a `simulated_` outcome and contacts nobody.

## What to build

1. **Incoming call route.** A public Plivo answer callback for Mira's number that has no session ID in its path. Check the V3 signature and that the called number is Mira's. Create the session here, then return Stream XML. Treat a repeated callback for the same call ID as the same call.
2. **Telephone audio.** Connect Plivo's 8 kHz mu-law stream to Mira's existing voice session. Support interruptions, and use Plivo's playback acknowledgements for the readback step in place of the browser's.
3. **Simple identity.** Save the caller's number and name with the booking. To hear about or change an existing appointment, the call must come from the number saved with it and the caller must give the matching name. If either does not match, reveal nothing and offer a person or a callback. Never use a code.
4. **New patients.** Anyone can book. If the number and name are not known, create the patient from the name and caller number as part of the booking. If the number is hidden, ask for a callback number.
5. **Spoken confirmation.** Read the exact doctor, date and time back, and commit only after a clear spoken yes. Keep the current transaction and expiry rules. That yes is the confirmation, so save a phone booking or a rescheduled time as `confirmed`, with no second confirmation step.
6. **Human help.** For a possible emergency, tell the caller straight away to call 112 or go to the nearest emergency department. For other requests, transfer to a configured hospital number. If nobody answers, say so and record a callback request. Record the real result, never a simulated one.
7. **Failures and limits.** If speech recognition, Gemini or speech output fails, apologise and offer the human number instead of leaving silence. Limit call length, and play a busy message above the concurrent call limit. One backend process handles one AI call today.
8. **Public access.** Expose only the new callback and media stream through Caddy. The dashboard, operator API and simulator stay private.
9. **Separate switch.** Add an inbound setting that is off by default and independent of `LIVE_CALLS_ENABLED`, which controls outbound dialling. Do not change Arjun or the outbound flow.

## Dashboard data

`GET /calls` and `GET /calls/{id}` should return telephone calls too. Add `channel: 'phone' | 'browser' | 'text'` and `caller`, a masked number or `null`. Real calls must be distinguishable from tests.

## Corrections to the current build

The phone flow in `voice/mira_phone_identity.py` follows an earlier version of this document. Change these before the first real call:

1. **Start with the patient's need.** The greeting now asks for the full name first. Greet, ask how Mira can help, and let the patient speak.
2. **Remove date of birth** from the questions, the matching and the readback. Follow "Simple identity" and "New patients" above.
3. **Do not ask for a phone number** when the caller's number is visible. Ask only if it is hidden.
4. **One readback only:** name, doctor, date and time together, then one yes.
5. **Save phone bookings and rescheduled times as `confirmed`.** `services/mira_mongodb.py` still saves both as `booked`, which the dashboard shows as "Pending confirmation". Leave the simulator as it is.
6. **List emergency calls.** `GET /assistance-requests` leaves out phone calls that ended with `emergency_guidance`. Include them as open requests with the reason `emergency`.
7. **Return a number staff can call back.** Add `callback_number` to each open assistance request, unmasked, for signed-in users only. The number is masked everywhere else, so nobody can return the call today. Never log it.

## Transfer number setting

The owner must be able to change the transfer number from the dashboard, without editing `.env` or restarting the backend. Store it in MongoDB. The number given during setup is only the starting value. Read it at the moment of each transfer, so a change applies to the next one.

Under `/api/mira/hospital`, with the existing sign-in and dashboard origin check:

- **`GET /settings/transfer`** returns `{ number: string | null, version: number, updated_at: number | null, updated_by: string | null }`. Return the full number, because the owner needs to check it. Never log it.
- **`PUT /settings/transfer`** with `{ number: string | null, version: number }` returns the same shape. `null` turns transfers off.
  - Accept Indian mobile and landline numbers in `+91` format. Otherwise return 422 `invalid_number`.
  - Reject Mira's own number with 422 `transfer_loop`.
  - Return 409 `settings_changed` if `version` is out of date.
  - Keep a history of changes: who, when, old number and new number.

Saving a number must not place a call. During a call, if the caller's own number is the transfer number, skip the transfer and offer a callback.

## Save every phone call

The owner wants the audio and the full conversation of each phone call saved on the backend. Build this before the first test call. Reuse `StereoRecording` and the MP3 encoding in `voice/storage.py`.

Folder: `backend/recordings/mira/YYYY-MM-DD/HHMMSS_<call id>/`, using IST. It is already ignored by git.

| File | Contents |
|---|---|
| `conversation.mp3` | The whole call in stereo: caller on the left, Mira on the right |
| `conversation.txt` | Readable conversation: time, speaker and words |
| `conversation.json` | The same turns as data, marking replies that were interrupted or not fully played |
| `call.json` | Call ID, start, end, duration, masked number, patient ID, appointment IDs, outcome, Plivo hangup cause and any errors |

- **Tell the caller first.** The greeting becomes: "Hello, this is Mira, the hospital's AI assistant. This call is recorded. How can I help?" Start saving only after that notice has played. If the caller asks not to be recorded, stop, delete the audio and conversation, and carry on with the booking.
- **Save on every ending:** normal goodbye, caller hang-up, time limit or error. Write after the call so it never delays Mira's replies. If MP3 encoding fails, keep a WAV and record the error.
- **Do not auto-delete these files.** The existing seven-day clean-up must not touch this folder during the trial.
- **Keep them private.** Never expose them through the tunnel or write their contents to logs.
- **Separate setting:** `MIRA_RECORDING_ENABLED`, off by default. Turn it on for the approved test call.
- **Test without calling:** run a simulated phone call, then check that the MP3 plays, has both voices and the right length, and that all four files exist. Also test a sudden hang-up and a caller who refuses recording.

## Done when

- Automated tests cover signature failure, duplicate callbacks, wrong identity, unknown caller, interruption, unclear confirmation, slot taken mid-call, provider failure, hang-up before confirmation and emergency wording.
- With the owner's approval of the cost, one real call from a mobile books an appointment that appears on the dashboard, and hanging up before saying yes books nothing.

## Before real patients

- Confirm that the Plivo number can receive calls and that its India compliance covers this use.
- Move real patients to a separate database that the simulator's reset cannot reach.
- Tell callers at the start that they are speaking with an AI assistant.
