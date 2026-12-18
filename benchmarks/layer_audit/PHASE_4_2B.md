# Phase 4.2B Conversational Reliability Refinement

**27 of 32 Phase 4.2B provider tests passed.** The frozen text gate failed, and `CASCADE_OPENING_CONTEXT_ENABLED` is `false` for normal calls. The revision is isolated to the opt-in cascade prompt and request assembly. [Phase 4.2B individual grades and traces](./_local/refinement-text-20261211-150011-982d00/EVALUATION_REPORT.md) · [Phase 4.2 source trace](./_local/focused-text-20261211-144327-a4056d/metrics.json)

## First failure boundary in the six Phase 4.2 cases

| Case | Exact evidence and first divergence | Attribution |
| --- | --- | --- |
| 01 Capabilities after interruption | Gemini received a separate user-role JSON message containing the superseded purpose question. The last caller request asked about capabilities. The first generated sentence restated the call purpose and identity. | History interference occurred in generation. The correct latest request reached the service. A separate historical user turn was a competing cue, with no causal isolation from the old policy. |
| 02 Capabilities repeated | The rendered request was byte-identical to case 01. Gemini dropped the previous purpose but began with `I am an AI voice assistant`. | The unwanted identity preface first appeared in generation. The different replies to identical requests demonstrate response variability. The frozen criterion expressly forbade an identity preface. |
| 03 Purpose after opening | The one-message request had no caller history. The system instruction already required one brief purpose statement and a stop. Gemini gave the reason, then advertised help and asked a question. | Instruction following failed after the correct purpose. Broad helpfulness and generic length guidance were redundant with the narrower rule. The trace does not show a contradictory command to ask a question. |
| 06 Purpose paraphrase | There was no caller history. Gemini gave the verified purpose, then added `I am Aira, an AI voice assistant from AiraLexo` and a follow-up. | The standalone identity repeat first appeared in generation. The old verified purpose used first-person opening wording. Its influence is plausible and requires a controlled comparison. |
| 08 Requested identity | The trusted identity named Aira, AiraLexo and the AI role. The concise branch had removed the legacy sentence that explicitly attributed Aira’s development to AiraLexo. Gemini replied `built by Google` when asked who built Aira. | The missing developer field is a confirmed grounding gap in the assembled input. The reply confused the underlying model provider with the application’s developer. |
| 19 Incomplete recognition | Earlier transcripts were `Software company. In order Budget..` and `CRM. Mobile App Development.` Gemini identified a missing amount but asserted the caller wanted CRM and mobile development. | The transcript left those terms as mentions. The first incorrect assumption was in Gemini’s reply. The frozen criterion required clarifying the CRM meaning as well as handling the missing budget. |

The raw requests carried confirmed opening status in all six trials. The provider deltas reproduce the graded replies verbatim. The original failures match their saved criteria. The traces support removing duplicate guidance and strengthening provenance. They do not establish that a prompt change by itself will reliably change generation.

## Implemented changes

- The experimental [prompt builder](../../backend/app/voice/prompts.py) now uses one policy. It removes the stacked platform, legacy and candidate instructions from the experimental path. The default English candidate’s static system prompt fell from 6,405 to 3,332 UTF-8 bytes. The app’s actual greeting remains application-controlled. The default verified purpose is described as a reason, while explicit operator-configured purposes retain their text.
- The verified agent record contains the configured name, displayed company, AI role and **AiraLexo as the application developer**. The separate underlying model record identifies **Google Gemini**. Operator notes supply business context. Capabilities and permissions come from the application. The reply attributes the assistant and model according to what the caller asks, without inferring ownership.
- The [context builder](../../backend/app/voice/history.py) keeps chronological transcript evidence and the verbatim latest caller utterance in labeled sections of **one caller message**. Earlier caller evidence retains the request status, and only acknowledged assistant replies enter history. The app preserves its existing per-call history limits and language state. The audit and simulator still score only the latest utterance.
- The new evidence rule carries forward clear caller facts and explicit corrections, including unaffected list items. A bare mention can be reported as a topic, and it becomes a requirement only when the dialogue establishes that meaning. An essential missing detail warrants one focused clarification. A clear list edit gets a direct answer.

An offline test exposed a Pipecat adapter behavior during development. Sending two separate text parts caused the installed adapter to append a copy of the system prompt as a caller turn. The final implementation uses one text part, and regression tests check the actual SDK-bound shape. The provider test plan uses the corrected format.

## Offline verification

**228 backend tests and 37 audit, simulator and Voice AI Lab tests passed.** They cover identity attribution fields, exact request boundaries, superseded facts, confirmed playback, language preference, and the existing consent, authorization and interruption paths. The three production-default system prompts were verified byte-for-byte against the archived baseline. Deepgram endpointing remains 600 ms. The evaluator makes one Gemini request per case.

## Controlled real-provider evaluation

Plan `953690e54f9ab43e` reserves a maximum estimated **US$0.50** for 32 synthetic text requests and a six-minute limit. The planning bounds are 134,678 input-token proxy units and 32,768 output and thinking tokens. The model configuration is the existing Gemini Flash setup, and the estimator and runner verify the rendered request digests. [Gemini API pricing](https://ai.google.dev/gemini-api/docs/pricing)

| Cohort | Requests | Coverage |
| --- | ---: | --- |
| Development | 20 | All six original failures and the 14 previous passes, with their original criteria |
| Development repeats | 4 | Exact repeats of the interrupted capability, paraphrased purpose, creator attribution and incomplete transcript requests |
| Held-out | 8 | Unseen capability, purpose, developer/provider, explicit Tamil identity, ambiguity, clear edits, general arithmetic and language-switch questions |

The frozen standard requires every case to satisfy its criterion, with zero unsolicited introduction or role prefaces, correct identity grounding, appropriate handling of uncertain facts, and preserved outcomes in the previously successful cases. Each repeat is graded individually. The held-out set is separate from the examples used for failure analysis. [Held-out cases](context_holdout.json)

The approved run passed 16 of 20 development cases, three of four repeats and all eight held-out cases. Estimated Gemini usage was **US$0.04596**. Two full unsolicited introductions and three other failing replies prevented a pass. Four original development failures passed, while the website-priority omission and a Tamil capability introduction were regressions. The two unclear CRM replies avoided the old unsupported assumption but still omitted the required clarification.

End-to-end voice validation depends on a passing provider text result and a separately authorized voice plan. The Phase 4.1 speech-recognition losses and observed STT latency outlier are outside this text experiment.
