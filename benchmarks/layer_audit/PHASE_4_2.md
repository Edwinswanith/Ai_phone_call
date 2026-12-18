# Phase 4.2 Conversational Intelligence and Context Reliability

The candidate passed offline regressions and 14 of 20 focused provider tests. `CASCADE_OPENING_CONTEXT_ENABLED` remains `false` for normal mobile calls. The focused gate failed. See the [reviewed provider results](./_local/focused-text-20261211-144327-a4056d/EVALUATION_REPORT.md) for the individual grades and rollout decision.

## Confirmed Phase 4.1 findings

| Trial | What Gemini received | What Gemini added |
| --- | --- | --- |
| Capabilities after interruption, first trial | Confirmed opening, a superseded call-purpose question in a separate user-role message, and a new capabilities question | An opening-purpose preface before answering capabilities |
| Capabilities after interruption, second trial | The same conversation state and caller wording | Aira’s name, role, company and the old purpose before answering capabilities |
| Purpose after opening | Confirmed opening and one direct purpose question, with no earlier caller turn | A fresh name, role and company introduction after the correct reason |
| Purpose after confirmed reply | Confirmed opening, an earlier answered purpose question, and a new purpose question | A fresh identity sentence after the correct reason |

The extra text was already present in Gemini output. The two purpose cases show that the opening flag and verified reason still allowed a fresh introduction. The interrupted cases also exposed a competing older question on its own user-role message. The four exact inputs and responses remain in the [Phase 4.1 comparison](./_local/after-20261211-140628-82a54c/LAYER_AUDIT_INTERACTIVE.html).

The final mixed-language request still contained earlier website development and the recognized `Iautomation` phrase. Gemini dropped them while recapping the list. The eight-lakh budget and the instruction to remove CRM were already absent from raw Deepgram finals. Both audio runs produced mostly English recognition for the mixed-language fixtures. In the candidate run, Gemini replied in English on all three early mixed-language turns before the caller requested it.

## STT transport and timing

I matched the G.711 encoding of the two affected synthetic fixtures against the captured inbound byte stream in both runs. The expected waveform reached the app, and decoded bytes matched the audio sent to the SDK. Deepgram confirmed the `en` and `ta` hints and tagged every affected nonempty final as English. Nova-3 supports Tamil with multilingual hints, which bias recognition instead of forcing a language. The pinned fixtures used eSpeak NG Tamil and Microsoft Heera Indian English. The traces establish where the loss occurred. They cannot resolve whether the synthetic pronunciation, the mixed-language acoustics or Deepgram’s decoder caused each omission. [Nova-3 language prompting](https://developers.deepgram.com/docs/nova-3-language-prompting)

| First capabilities turn | Baseline | Phase 4.1 candidate |
| --- | ---: | ---: |
| Last matched speech sample sent to SDK to raw STT final | 779 ms | 2,803 ms |
| Raw final to committed turn | 1.25 ms | 1.20 ms |
| Raw final to Gemini request | 8.00 ms | 8.53 ms |
| Maximum observed inbound queue age in that scenario | 1 ms | 2 ms |

The candidate’s first nonempty interim arrived 2.67 seconds after the fixture’s speech-end clock. Its final followed about 118 ms later, with `is_final=true` and `speech_final=false`. The local trace isolates the delay before the raw STT response. It has no provider-side timestamps to divide that interval between transport and recognizer processing. The app kept its 600 ms endpointing and existing turn thresholds. [Deepgram endpointing and interim results](https://developers.deepgram.com/docs/understand-endpointing-interim-results/)

## Candidate changes

- `backend/app/voice/prompts.py` presents persistent identity, verified purpose, capabilities, operator guidance and current response rules in distinct sections. A purpose-only answer ends after the verified reason. A capability answer starts with the relevant help. Direct identity and reintroduction requests retain their distinct handling.
- `backend/app/voice/history.py` and `pipeline.py` supply bounded chronological caller evidence and confirmed assistant replies, then the exact latest caller message. The memory guidance applies list changes to named items, keeps unaffected facts, and uses newer explicit corrections for the affected values. The candidate uses one Gemini request per turn.
- `backend/app/voice/recognition.py` and `session.py` track explicit supported language requests per call after a caller turn commits. A borrowed business term and a recognizer language tag leave the existing preference in force. The preference goes into Gemini’s application state as a language code. The text fixtures cover Tamil, Tanglish and switching in both directions.

## Verification and approved plan

**224 backend tests and 36 audit, simulator and Voice AI Lab tests passed.** The targeted backend cases cover context boundaries and exact Gemini request shape, older fact retention after interruption, dialogue isolation and language selection. The audit test validates one request per text case, a single SDK attempt, and review criteria kept outside model input.

The focused plan includes the four previous failures, paraphrases and previously unseen requests. The planning bounds were 145,679 input-token proxy units and 20,480 output and thinking tokens. Plan `a667a3596402be33` used US$0.04721 in estimated Gemini usage against the US$0.41 cap. The plan contains synthetic text only. [Gemini API pricing](https://ai.google.dev/gemini-api/docs/pricing)

```powershell
# From the repository root
.\backend\.venv-phase2\Scripts\python.exe -X utf8 -m benchmarks.layer_audit.run plan-focused-text
```
