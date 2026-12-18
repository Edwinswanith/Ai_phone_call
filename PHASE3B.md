# Phase 3B Voice Recognition

## Deployed baseline and recommended settings

The default remains **Tamil + English / Tanglish**, with no vocabulary group, 600 ms endpointing, and raw 8 kHz caller audio. Use **Indian English** for an English-only test. Use **Tanglish** when callers may switch between English and Tamil. Enable a vocabulary group only when its terms fit the call.

| Component | Effective baseline and recommended default |
| --- | --- |
| Deepgram Nova-3 | India streaming endpoint, `nova-3`, `language=multi`, repeated `language_hint=en&language_hint=ta`, provider-selected version reported as `2026-10-16.2` in this run |
| Media | Plivo G.711 μ-law at 8 kHz. Pipecat decodes to linear16 PCM at 8 kHz and sends one channel to Deepgram. Flux produces linear16 at 8 kHz for the existing Plivo playback path. |
| Recognition options | Interim results, smart formatting, punctuation, and model-improvement opt-out enabled. Endpointing 600 ms. The baseline omits keyterms, the separate `UtteranceEnd` query parameter, provider VAD events, and model version pinning. |
| Silero and Smart Turn | Silero confidence 0.7, minimum volume 0.6, start 0.2 s, stop 0.65 s. Smart Turn v3 uses 1.45 s silence fallback, 500 ms pre-speech and an 8 s analysis window. Pipecat STT wait budget is 1.0 s measured from speech end. The outer turn and stalled-finalization fallbacks remain 4 s. |
| Gemini | `gemini-3.5-flash` streaming, temperature 0.4, maximum 512 generated tokens, Pipecat's automatic thinking setting, full current-call context, existing system prompt and disclosure. Phase 3B.1 verified that Pipecat sends `minimal` for this alias. |
| Flux | `flux-meena-en` and `flux-kavya-ta`, regional WebSocket reuse, cancellation, and consent playback as before. The response text chooses the TTS voice independently of STT. |

Installed libraries were Pipecat 1.18.0, Deepgram SDK 7.22.0, Google Gen AI 3.8.0, and websockets 17.4. Tests exercised the actual SDK URL builder after Pipecat setup and checked the repeated language hints and keyterms, model, sample rate, encoding, channels, and opt-out. Live India replay confirmed both requested hint orders were reported as `en` and `ta`. Indian English and Tamil monolingual replay used model revisions `2025-04-17.21547` and `2026-08-06.28670`. [Language prompting](https://developers.deepgram.com/docs/nova-3-language-prompting) · [Supported models](https://developers.deepgram.com/docs/models-languages-overview/) · [Streaming API](https://developers.deepgram.com/reference/speech-to-text/listen-streaming)

The dashboard separates **Start language** from a call's fixed recognition profile in **Advanced recognition settings**. The profiles send `en-IN`, `ta`, `multi` with English/Tamil hints, or unhinted `multi`. Profile and vocabulary never change mid-utterance. The detected language badge uses multiple confident tagged words. Missing or unfamiliar language tags can leave the badge unconfirmed while valid text continues through Pipecat. Confidence is used for the badge, with no new text rejection threshold. Existing transcript and recording consent controls remain in force.

## Recognition screening

Nine synthetic clips, three per language group, were replayed in real time on the same 8 kHz mono signal for every candidate. The separate synthetic held-out set contains nine clips and was never used to choose settings. Synthetic voices, speaker changes in some mixed clips, and the small sample limit generalization to human accents or natural Tanglish. Human WER, CER, and live latency improvements remain unverified.

| Configuration | English WER / CER | Tamil WER / CER | Mixed WER / CER | Keyterms heard |
| --- | ---: | ---: | ---: | ---: |
| A live, `multi` with `en, ta` | 6.2% / 4.0% | 11.8% / 3.1% | 38.7% / 42.3% | 12/15 |
| A unhinted, `multi` | 9.4% / 10.6% | 11.8% / 3.1% | 35.5% / 34.3% | 12/15 |
| B, `en-IN` | 3.1% / 0.7% | 100.0% / 100.0% | 38.7% / 46.9% | 12/15 |
| C, `ta` | 53.1% / 47.7% | 23.5% / 5.4% | 29.0% / 20.6% | 8/15 |
| D, `multi` with `ta, en` | 6.2% / 4.0% | 11.8% / 3.1% | 38.7% / 42.3% | 12/15 |
| E, D plus combined keyterms | 3.1% / 3.3% | 11.8% / 3.1% | 32.3% / 36.0% | 13/15 |

Unhinted results included four words in Devanagari or Telugu script. The live configuration and reversed hint order had zero in these clips. Hints are a bias, so an unanticipated language can still be returned. In the held-out comparison, the combined vocabulary improved exact-term recall from **4/7 to 6/7** with zero prompted false terms in either group. English WER/CER changed from 6.2%/2.7% to 0.0%/0.0%, Tamil held at 23.8%/4.4%, and mixed speech worsened from 28.1%/32.3% to 34.4%/45.5%. This supports optional prompting and keeping it off by default. The benchmark compared the combined list. The dashboard lets operators select only Business, Salon, or Geography, and the individual groups have no separately measured accuracy claim. [Deepgram keyterms](https://developers.deepgram.com/docs/keyterm)

## Endpoint and model timing

Replay finalization measures receipt of the first naturally arriving `speech_final` after the authored clip end. A signal more than 80 ms before that end is counted as early. Results finalized by `CloseStream` are excluded from the latency samples. These are provider events, so they are not actual Pipecat turn completions or duplicate Gemini calls.

| Endpointing | Median | P95 | Timed clips / 9 | Early signals |
| --- | ---: | ---: | ---: | ---: |
| 600 ms baseline | 803 ms | 878 ms | 5/9 | 0 |
| 200 ms | 378 ms | 403 ms | 7/9 | 4 |
| 300 ms | 488 ms | 523 ms | 7/9 | 4 |
| 400 ms | 593 ms | 693 ms | 6/9 | 2 |
| 500 ms | 681 ms | 741 ms | 6/9 | 2 |
| 400 ms + `utterance_end_ms=1000` | 585 ms | 616 ms | 6/9 | 2 |

The last variant emitted seven `UtteranceEnd` events. Pipecat sends `Finalize` on a Silero VAD stop and gates the user turn on Smart Turn plus transcript completion or its existing fallback. Deepgram's `is_final` is a stable transcript segment, while `speech_final` indicates its own endpoint. The optional `UtteranceEnd` event is counted for diagnostics and does not start a new turn timer. Regression tests cover a finalized segment during a pause and replayed duplicate segments. The shorter candidates emitted earlier results during authored pauses, so the live 600 ms endpoint and local turn settings were retained. [Endpointing](https://developers.deepgram.com/docs/endpointing) · [Interim results](https://developers.deepgram.com/docs/understand-endpointing-interim-results) · [Utterance End](https://developers.deepgram.com/docs/utterance-end)

Four paired Gemini requests checked facts from prior turns in English, Tamil, and mixed language, with 4 default and 4 MINIMAL requests. First visible-token median was **2,507 ms vs 1,164 ms** and completion median was **2,602 ms vs 1,344 ms**. Both returned the facts with no empty or truncated responses. MINIMAL passed three of four exact output checks because it hyphenated the expected word as “f-i-f-t-y.” Default passed all four. The sample was too small to establish matching conversation quality, so the existing default was retained. [Gemini thinking](https://ai.google.dev/gemini-api/docs/thinking)

This earlier comparison used the REST API's default thinking for its control. [Phase 3B.1](PHASE3B1.md) uses the installed Pipecat streaming service and measures the setting actually sent by the app.

The prior live observations of 723 ms STT median and 1,738/2,620 ms median/P95 speech-end-to-first-audio-send are context only. This phase provides no matched production telephone latency or full browser-to-handset improvement measurement.

## Incoming audio level

The newest consented 166.5 s stereo MP3 was decoded locally. In 20 ms frames above approximately −42 dBFS, the caller measured **−31.1 dBFS RMS** and the AI measured **−16.4 dBFS RMS**. Peaks were **−11.3** and **−1.5 dBFS**, respectively. There were no clipped decoded samples. The caller's quiet-frame median was **−66.1 dBFS**, about 35 dB below active RMS. This archive measurement follows recording and MP3 encoding. It cannot establish clipping or noise at the original handset input.

Three synthetic clips replayed at the measured quiet level produced the same **11 word edits over 28 words** before and after +6 dB gain capped at −3 dBFS. Live caller processing remains raw. The new pre-STT diagnostic measures active and quiet RMS, peak, and full-scale samples on the decoded PCM without retaining those audio buffers.

## Reproduce the runs

Run from `backend` with the Phase 2 environment.

```powershell
.\.venv-phase2\Scripts\python.exe -m benchmarks.phase3b --split screen
.\.venv-phase2\Scripts\python.exe -m benchmarks.phase3b --prepare --split all
.\.venv-phase2\Scripts\python.exe -m benchmarks.phase3b --split heldout --configuration A-live --configuration E-keyterms
.\.venv-phase2\Scripts\python.exe -m benchmarks.phase3b --gain
.\.venv-phase2\Scripts\python.exe -m benchmarks.phase3b --gemini
```

The 30 clips have ten manually authored references each for English, Tamil, and mixed speech. The manifest separates screening, development, and held-out examples. It includes pauses, short and long requests, vocabulary, and deterministic background noise. Use `--manifest` and a separate `--output` directory to supply authorized human PCM clips named by sample ID, with matching, independently checked transcripts. PCM is signed 16-bit little-endian, mono, 8 kHz. Synthetic audio and raw result JSON are Git-ignored under `backend/benchmarks/.runs`. Keeping the same clip files keeps the audio identical across configurations.

The scorer applies NFC, Unicode case folding, and treats punctuation and symbols as token separators while retaining letters, digits, and combining marks. WER uses whitespace-delimited words and CER uses Unicode code points with spaces removed. It keeps Tamil and Latin spelling distinct, including colloquial forms and spelling variants. Keyterm recall uses exact normalized phrases. Counts are pooled within each language group. There is no assumption that an AI transcript is the reference.

The Deepgram management endpoint returned HTTP 403 for the billing balance, and Gemini returned HTTP 200 for model availability. The bounded benchmark used **123 STT connections and 738 seconds of transmitted audio**, **48 TTS requests and 1,773 submitted characters**, and **8 Gemini requests**. The Gemini responses reported 4,040 total tokens including 1,175 thought tokens. These are benchmark usage measurements, not invoice totals. The final readiness check used the application's separate short provider probes. No phone call was placed.

## Rollback

Select **Tanglish** and **None** in the dashboard. Restore the values from `backend/.env.example` for `STT_DEFAULT_PROFILE`, `STT_DEFAULT_VOCABULARY`, `STT_ENDPOINTING_MS`, `STT_UTTERANCE_END_MS`, `STT_VAD_STOP_SECONDS`, `STT_TURN_STOP_SECONDS`, and `STT_TURN_TIMEOUT_SECONDS`. Remove `GEMINI_THINKING_LEVEL` to restore Pipecat's model-specific default, and set `STT_AUDIO_DIAGNOSTICS_ENABLED=false` to disable the new input meter. Restart FastAPI and verify voice providers. The model family, voices, public routes, and credentials require no rollback.

## Implementation and verification

- Backend configuration and behavior changed in `backend/app/config.py`, `backend/app/api/conversations.py`, and `backend/app/voice/{recognition,audio_quality,pipeline,preflight,session}.py`. Dashboard types and controls changed in `frontend/src/lib/conversations.ts` and `frontend/src/components/ConversationPanel.tsx`.
- The new regression tests are in `backend/tests/test_recognition_profiles.py`. The benchmark runner and reference manifest live in `backend/benchmarks/`. Configuration examples are in `backend/.env.example`, and `.gitignore` excludes benchmark run data.
- All 89 backend tests passed. The frontend build passed and lint reported existing component-export warnings. Chromium verified the profile controls, independent greeting language, vocabulary selection and restored operator session with calls disabled.
- FastAPI was restarted on port 8000. React remained on port 5173. All four providers verified, and Plivo reported no live or queued calls. The signed callback probe reached FastAPI through the existing Cloudflare tunnel and Caddy. An unsigned public WebSocket and public access to the operator API were rejected.
