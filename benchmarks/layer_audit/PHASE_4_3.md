# Phase 4.3 Controlled End-to-End Voice Validation

The benchmark is prepared under plan `7088d82469d585ac`. It covers six scenarios in three arms, with 18 signed local sessions and 81 scheduled caller utterances. The provider run requires approval of the **US$6.44** estimated ceiling. The wall limit is **49 minutes 54 seconds**. [Frozen plan](./_local/voice43-7088d82469d585ac-plan.json)

## Matched arms

| Arm | Gemini setting | Conversational path |
| --- | --- | --- |
| Original | Current `gemini-3.5-flash` alias, minimal | Current normal-call cascade with the candidate flag off |
| Primary | Same alias and thinking | Validated prompt, context, history and response guard, enabled in the isolated worker |
| Challenger | `gemini-3.8-flash`, low | Same optimized path as the primary arm |

All arms use the existing Deepgram India configuration. Nova-3 uses multilingual recognition with English and Tamil hints. Flux uses `flux-meena-en` and `flux-kavya-ta`. The signed simulator sends G.711 µ-law at 8 kHz through the production media handler. It records playback locally and uses an isolated recipient, consent record and recording store. The runner checks the reported Gemini version against the plan. The normal mobile setting is `CASCADE_OPENING_CONTEXT_ENABLED=false`.

## Scenarios

| Scenario | Language | Caller turns per arm | What is scored |
| --- | --- | ---: | --- |
| Opening and questions | English | 6 | One application introduction, direct capabilities and purpose answers, requested identity and reintroduction, a rainbow explanation and the invoice/receipt cross-question |
| Business memory | English | 6 | Budget and headcount corrections, spoken list additions and removals, retention of unaffected requirements |
| Interruption and recovery | English | 4 | Two caller interruptions scheduled 300 ms after playback starts, under the same buffered network profile for every arm |
| Tamil conversation | Tamil | 3 | Small-business guidance, a short follow-up, arithmetic, intelligibility and prosody |
| Tanglish corrections | Tanglish and English | 4 | Retained budget and earlier services, removal of CRM, mobile-app addition and a requested switch to English |
| Ambiguity and cutoff | English | 4 | An unresolved reference, a deliberately unfinished dispatch date, unconfirmed alerts and a targeted clarification |

The 27 WAVs are checked against the frozen hashes. Twenty-three reuse the Lab waveform bytes. Four were synthesized locally with eSpeak NG and resampled to 8 kHz with FFmpeg. The same clips, ordering, stimulus gates and per-case network seed apply to every arm. Arms rotate within scenario blocks to reduce time-order effects. [Scenario utterances and checks](voice43_cases.json)

## Evidence and acceptance

Each session records timestamped inbound audio, exact interim and final Deepgram output, committed caller turn, exact Gemini input and raw deltas, guarded Flux text, provider PCM, transmitted µ-law and the final simulated playback. The HTML report provides per-turn audio clips, complete playback, consented stereo MP3 and transcripts. It compares end-of-speech to first simulated playback, interruption onset to audible stop, recognition word and character errors, delivered turns and scenario completion. It reports median, P95 and sample counts for observed timing. Unreached interruption triggers remain visible.

Review audible openings and voice naturalness from the actual playback tracks. The text trace alone cannot certify what played. The listening worksheet records opening counts, unsolicited introductions with timestamps, requested identity accuracy and naturalness from 0 to 4. To assign an ambiguity, memory or reasoning miss, compare the fixture with STT, the exact Gemini request and response, the guarded text and the played audio in order. The first incorrect stage determines the attribution.

The diagnostic preserves the production release gate and the outstanding Phase 4.2D findings. Each leg is bounded by its reserved usage. The run stops for budget exhaustion, stale playback, unauthorized retention, a mismatched served model, trace truncation or elapsed wall time. Synthetic replay timing describes the local peer. No telephone call or production setting change is part of this plan.

## Estimated provider usage

| Service | Planned upper reservation | Estimate |
| --- | ---: | ---: |
| Deepgram Nova-3 | 47 minutes | US$0.43 |
| Deepgram Flux | 62,550 characters | US$2.81 |
| Gemini | Up to 117 requests, 1,404,000 input proxy units and 119,808 output and thinking tokens | US$3.18 |
| **Total rounded ceiling** | | **US$6.44** |

The meter uses the existing conservative rates and counts the fixed welcome and recording notice. The report will show observed usage with reservation estimates where provider usage is missing. [Deepgram pricing](https://deepgram.com/pricing) · [Gemini API pricing](https://ai.google.dev/gemini-api/docs/pricing)

## Offline verification and execution

**254 backend tests and 42 audit, simulator and Voice AI Lab tests passed.** The prepared-pack regression traversed the signed simulated media route, checked the challenger request settings and confirmed metering, guarded Flux text and playback artifacts with local stand-ins. The offline report test rendered paired evidence and audio players. FFmpeg's `libmp3lame` encoder is available.

After approving the exact scope, execute from the repository root in PowerShell.

```powershell
.\backend\.venv-phase2\Scripts\python.exe -X utf8 -m benchmarks.layer_audit.voice43 run --approve 7088d82469d585ac --max-usd 6.44
```

The worker writes a separately named run under `_local/` with `VOICE43_AUDIT.html`, `VOICE43_LISTENING.html`, the listening worksheet and raw evidence. The approval receipt is single-use.

## Executed comparison

Approved plan `7088d82469d585ac` produced 17 saved session records and 13 stereo playback recordings. One challenger slot was interrupted before its trace was saved. The original clock and budget governed the continuation, which ran the untouched slots. The release gate remains closed after acoustic confirmation of a repeated introduction in the optimized minimal arm. [Measured results and failure attribution](./_local/voice43-review-20261211-170901-e1249c/RESULTS.md) · [Interactive audit](./_local/voice43-review-20261211-170901-e1249c/VOICE43_AUDIT.html)
