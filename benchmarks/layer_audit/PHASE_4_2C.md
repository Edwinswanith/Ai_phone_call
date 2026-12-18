# Phase 4.2C Conversational Reliability

The candidate is gated by `CASCADE_OPENING_CONTEXT_ENABLED=false` for normal calls. The local settings check read 600 ms Deepgram endpointing and `gemini-3.5-flash` with minimal thinking. With the candidate off, English, Tamil and Tanglish default system instructions matched the pinned Phase 4.1 production baseline byte for byte.

## Phase 4.2B failure analysis

The five failed rows were matched to their serialized Gemini requests. Concatenating each row's recorded response deltas reproduced the graded text. [Phase 4.2B report and traces](./_local/refinement-text-20261211-150011-982d00/EVALUATION_REPORT.md)

| Case | First incorrect stage | Evidence |
| --- | --- | --- |
| 03 Purpose after opening | Gemini generation | Gemini had the verified purpose, acknowledged opening and no prior caller dialogue. It gave the purpose, then repeated the configured name, company and AI role despite the one-statement instruction. |
| 11 Budget and team corrections | Gemini use of available history | The exact request contained the earlier website plan and the later budget and headcount corrections. Gemini correctly recalled Chennai, eight lakh and four staff, but omitted the website. The caller had mentioned a website without ranking it first. The old `superseded` label on the earlier message could have distracted Gemini. |
| 13 Tamil capabilities | Gemini generation | Gemini received the latest capability question in Tamil with the opening confirmed. It began with a Tamil greeting and the complete application identity before answering. |
| 19 Incomplete recognition | Gemini response to ambiguity | The request carried the fragments `Software company. In order Budget..` and `CRM. Mobile App Development.`. Gemini described CRM as a mention and identified the missing budget amount. It left the material uncertainty about CRM unresolved. |
| 24 Exact repeat of incomplete recognition | Gemini response to ambiguity | The byte-identical request produced different wording and the same missing clarification. The frozen evaluation required asking what the CRM mention meant. |

The traces establish where the errors first appeared. The effect of the old history label and the general clarification instruction is a hypothesis for the paired evaluation.

## Candidate changes

- The trial [history builder](../../backend/app/voice/history.py) labels assertions, corrections, list changes and uncertain mentions within the existing bounded conversation. It distinguishes superseded questions from caller facts in turns whose replies were interrupted. A recap that refers to a still-unresolved topic can carry one linked pending clarification. The exact caller words remain in the history, and the latest utterance remains verbatim.
- The [system instruction](../../backend/app/voice/prompts.py) asks Gemini to retain unaffected details, report stated plans with their actual certainty, and ask one brief question when a missing detail matters. The application remains the source for the opening, permanent identity, call purpose and disclosure.
- The [opening guard](../../backend/app/voice/opening_guard.py) runs in the [Flux TTS service](../../backend/app/voice/pipeline.py) at Pipecat's existing sentence boundary. It requires acknowledged opening playback and an unambiguous capability or purpose question. It checks at most the first three sentences for an exact configured identity prefix or a standalone greeting. It preserves recognizable substantive continuations, requested identity answers and uncertain matches. An interruption cancels the guard for that reply along with the existing playback generation.
- The [controlled evaluation](context_eval.py) retains raw Gemini deltas and [projects the actual TTS text path](controlled_output.py) separately. It compares the raw and projected answers with the same frozen rubric. Each case calls Gemini once.

## Offline verification and overhead

**243 backend tests and 38 audit, simulator and Voice AI Lab tests passed.** The signed simulator exercised raw Gemini text, the Flux `Speak` payload, outbound audio, playback acknowledgment and stereo output using offline provider fixtures. Coverage includes requested reintroductions, unrelated facts after corrections, uncertainty, cancellation and stale frames.

The saved Phase 4.2B deltas were replayed 60 times. The table reports local processing time. Inference and audio latency require provider and voice measurements.

| Measured operation | Samples | Median | P95 |
| --- | ---: | ---: | ---: |
| Added history and guard-eligibility annotations per turn | 1,920 | 7.0 µs | 23.5 µs |
| Whole candidate context preparation per turn | 1,920 | 19.6 µs | 35.0 µs |
| Opening guard per checked sentence | 840 | 1.5 µs | 3.9 µs |

On the archived responses, the guard removed both unwanted introductions. The English purpose reply kept the verified reason and its meaningful help clause, so the projected reply still exceeded the frozen one-statement criterion. The Tamil capability reply kept the useful answer. Both ambiguous CRM inputs received a pending clarification note in the new context. Archived raw outputs cannot establish how the newly assembled requests will affect memory or clarification accuracy.

## Real-provider evaluation

Plan `b7488694f1775f7e` covers all 32 earlier cases, two additional repeats and six [new held-out questions](control_holdout.json). The conservative estimated ceiling is **US$0.62** for 40 synthetic Gemini text requests and a six-minute run. The existing meter reserves 167,113 input proxy units and 40,960 output and thinking tokens at the harness rates. Google documents that the configured 3.5 Flash alias routes to 3.6 Flash. [Gemini 3.5 Flash model documentation](https://ai.google.dev/gemini-api/docs/models/gemini-3.5-flash) · [Gemini 3.6 Flash pricing](https://ai.google.dev/gemini-api/docs/pricing#gemini-3.6-flash)

The acceptance gate requires every case to meet its frozen rubric, zero unsolicited introductions in both raw and projected output, and preservation of legitimate identity responses, useful content and previous passing behaviors. Projected speech is a text replay. Actual speech timing and Deepgram recognition of Tamil and Tanglish remain separate validation tasks.

The approved run completed all 40 requests, with **36/40 raw passes and 37/40 projected TTS passes**. The 32 matched cases improved from 27 to 29 passes, and all prior passes held. Gemini restored the website in the corrected recap. Both Tamil capability draws still produced an unrequested introduction. The guard removed the complete name, company and role version in one draw and retained the shorter name-only form in the other. The two CRM draws each missed part of the frozen criterion. One asked a generic question and omitted the missing budget. The exact repeat clarified CRM and still omitted the missing budget. The meter estimated **US$0.057648**. [Individual grades and results](./_local/controls-text-20261211-152453-62bbe4/EVALUATION_REPORT.md)

## Prepared model comparison

Proposal `c9010afe2eb3cb2d` freezes 14 cases across three text-generation settings in the existing Deepgram cascade. Each arm uses the same request content digests, temperature, output limit, context builder and TTS projection. The proposed order rotates the first arm between cases to reduce time-order effects. The local SDK produced the intended settings for all 42 requests. A live generation check will establish availability for each arm. [Model comparison proposal](./_local/controls-text-20261211-152453-62bbe4/MODEL_COMPARISON_PLAN.json)

| Arm | Requested model | Thinking |
| --- | --- | --- |
| Control | `gemini-3.5-flash` | Minimal |
| Thinking comparison | `gemini-3.5-flash` | Low |
| Model comparison at matched thinking | `gemini-3.8-flash` | Low |

The estimated ceiling is **US$0.66** for 42 synthetic text requests. Approval and execution are pending. The comparison must report actual served models, correctness and introductions at both stages, first-token median and P95, and usage. Only an arm that clears every criterion qualifies for a separately scoped voice validation. Google documents low thinking for both 3.6 and 3.8 Flash. The control retains the configured alias to match the observed deployment. [Gemini thinking levels](https://ai.google.dev/gemini-api/docs/thinking) · [Gemini 3.8 Flash](https://ai.google.dev/gemini-api/docs/models/gemini-3.8-flash)
