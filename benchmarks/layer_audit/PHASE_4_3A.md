# Phase 4.3A Introduction Guard and Benchmark Reliability

## Confirmed failures

The Phase 4.3 trace shows the exact committed caller text `Hi. What can you do?`. The guard’s direct-request check rejected the leading `Hi.` clause, so Gemini’s opening was submitted to Flux and played. The repair recognizes a leading salutation with or without a punctuation boundary and preserves the original caller text in context. A greeting alone allows a natural salutation. Requests for identity or reintroduction remain eligible for a direct answer. [Phase 4.3 evidence](./_local/voice43-review-20261211-170901-e1249c/RESULTS.md)

All three ambiguity sessions failed during Deepgram DNS resolution, before a caller fixture reached recognition. Both provider hostnames resolved and passed certificate-verified TLS in the new preflight. The earlier worker stopped during the challenger opening session. The available files establish the last recorded stage. The termination cause and provider usage for that slot are unverified.

## Offline verification

The regression suite exercises split Gemini chunks, sentence boundaries, English, Tamil and Tanglish, requested identity and reintroduction, explicit language switching, and a greeting-prefixed request after two interruptions. The signed simulator checks the raw Gemini stream, Flux text and audio packets separately.

For the exact failure, the new guard replayed the saved Gemini deltas and removed the first two Flux submissions. The remaining text matched the two original substantive submissions exactly. The after WAV reuses the original Flux PCM for those two sentences. Local acoustic transcription confirmed that the introduction disappeared and the useful answer remained. This reconstruction covers the observed failure. Fresh end-to-end provider audio and multilingual acoustic review are the next acceptance checks. [Before WAV](./_local/voice43a-offline-replay-20261211-174036-7b0c4f/before.wav) · [After WAV](./_local/voice43a-offline-replay-20261211-174036-7b0c4f/after.wav) · [Raw text and Flux inputs](./_local/voice43a-offline-replay-20261211-174036-7b0c4f/evidence.json) · [Local acoustic comparison](./_local/voice43a-offline-replay-20261211-174036-7b0c4f/acoustic-comparison.json)

## Benchmark controls

- Run DNS and verified TLS checks before each session. Leave blocked sessions unscored and record the failing endpoint and stage.
- Save the active session and its upper reservation before any provider use. Persist a progress journal with timing, attempt and failure metadata. Apply the existing consent checks to full audio and text before finalizing the trace.
- Limit Gemini SDK requests to a single attempt, block a second generation for the same committed turn, and block Deepgram STT reconnects within a paid benchmark leg. Cancel and join media tasks when the worker times out.
- Resume only sessions with no evidence of having started. Preserve the original deadline and the full reservation for the uncertain active session. The approval and continuation receipts are single use.

## Proposed provider validation

Plan `f3251466cfc56e3d` reserves **US$1.08** and **6 minutes 39 seconds** for three simulated sessions using the optimized minimal-thinking cascade. The plan contains 14 synthetic caller utterances and a maximum of 20 Gemini requests. The reservation uses the existing conservative benchmark rates. It allows about 5.90 STT minutes, 10,650 Flux characters, 240,000 input token proxy units, and 20,480 output and thinking tokens. [Frozen plan](./_local/voice43-f3251466cfc56e3d-plan.json) · [Scenario checks](voice43_intro_cases.json) · [Deepgram pricing](https://deepgram.com/pricing) · [Gemini pricing](https://aistudio.google.com/docs/pricing#gemini-3.6-flash)

Score audible unsolicited introductions against the actual simulated playback. Require both intended interruptions and zero stale playback. Preserve requested identity responses and compare useful answer text before and after the guard. Mark a missed STT intent or an unavailable audio segment inconclusive for the guard. The mobile candidate flag remains off. Phase 4.4 STT work can use these diagnostics offline while fresh provider audio awaits approval.

## Approved execution

Plan `f3251466cfc56e3d` ran all three simulated sessions under the approved budget and clock. Two sessions produced stereo recordings, and the run left the release gate closed. Misrecognized caller speech prevented the exact live reproduction and several multilingual checks. A Flux WebSocket opening timeout prevented the live interruption checks. The offline replay still verifies the fix for the exact original transcript. [Measured results](./_local/voice43-20261211-174509-e5b341/RESULTS.md) · [Interactive audit](./_local/voice43-20261211-174509-e5b341/VOICE43_AUDIT.html)
