# Phase 3B.1 Gemini Benchmark

## Decision

Keep `GEMINI_MODEL=gemini-3.5-flash` and leave `GEMINI_THINKING_LEVEL` unset. Pipecat 1.18.0 sends **minimal** thinking for this configured alias. Google returned **`gemini-3.6-flash`** on all 30 baseline streams. Changing the app configuration back to the 3.5 alias restores the tested request path. Google controls which model serves the alias.

The existing API key returned HTTP 200 on model lookup for both configured names, including `gemini-3.8-flash`. Model lookup reported versions `3.5-flash-05-2026` and `3.0`, respectively. Streaming responses identified the served models as `gemini-3.6-flash` for the 3.5 alias and `gemini-3.8-flash` for both 3.8 candidates. The serving version is the relevant result for this comparison.

## Matched streaming comparison

On 2026-12-10, the benchmark sent 30 scripted conversation turns per configuration, ten each in English, Tamil, and Tanglish. Each configuration received the same fixed conversation snapshots and existing AiraLexo system instruction for that language. Prior assistant replies in the snapshots were authored references so each candidate received identical input. The harness rotated the model order and streamed sequentially through AiraLexo's `ConversationGemini` wrapper, Pipecat 1.18.0, and Google Gen AI SDK 3.8.0. Temperature was 0.4 and the output limit was 512 across the three configurations. No changes were made to the app's prompt.

| Measure | Existing 3.5 alias, served by 3.6 · minimal | 3.8 Flash · low | 3.8 Flash · provider default |
| --- | ---: | ---: | ---: |
| Successful streams | 30/30 | 30/30 | 30/30 |
| Median first visible token | 558 ms | 1,891 ms | 3,496 ms |
| P95 first visible token | 842 ms | 2,858 ms | 5,471 ms |
| Median time to last visible text | 702 ms | 1,910 ms | 3,557 ms |
| P95 time to last visible text | 860 ms | 2,858 ms | 5,471 ms |
| Scripted facts passed | 28/30 | 30/30 | 29/30 |
| Context-dependent facts | 17/18 | 18/18 | 18/18 |
| Instruction checks passed | 26/30 | 27/30 | 29/30 |
| Facts, instructions, and normal stop | 24/30 | 27/30 | 27/30 |
| Output truncated at token limit | 0 | 0 | 2 |
| Prompt tokens | 13,208 | 13,208 | 13,208 |
| Visible output tokens | 568 | 525 | 485 |
| Thinking tokens | 0 | 0 | 9,024 |
| Total tokens | 13,776 | 13,733 | 22,717 |
| Estimated standard paid price | $0.01204 | $0.01187 | $0.04556 |

The rubric checks facts using normalized multilingual phrases, the requested language, brevity, and unsupported claims such as confirming an unsubmitted booking. Context scores use turns 2, 3, and 5 in each scenario, where facts or corrections from earlier turns are required. Fact scores for English, Tamil, and Tanglish respectively were **9/10, 9/10, 10/10** for the existing route, **10/10 in each** for 3.8 low, and **10/10, 9/10, 10/10** for 3.8 default. Manual review found that the baseline appropriately declined to confirm the booking in one lexical miss. The other miss contained a misspelled Tamil amount. These are rubric results for scripted text, and actual calls add STT, TTS, and network latency.

Low thinking improved the scripted quality scores slightly, but added 1.33 s to the median time before the first visible token. Provider-default thinking added 2.94 s and hit the output cap twice. The existing route is the preferred configuration for live turn-taking. Gemini 3.8 supports low, medium, and high thinking, with medium as Google's default. [Gemini 3.8 settings](https://aistudio.google.com/docs/models/gemini-3.8-flash)

The estimates apply the standard paid introductory rates of **$0.75 input and $3.75 output per million tokens** effective through 2026-12-31. Output includes thinking tokens. No cache hits were reported. The 90 requests total about **$0.0695** at those rates. The API key does not expose the project's remaining balance. All 90 requests succeeded with no quota failures. A separate live cancellation/follow-up check and the normal post-restart readiness checks are outside this estimate. [Gemini 3.6 pricing](https://aistudio.google.com/docs/pricing#gemini-3.6-flash) · [Gemini 3.8 pricing](https://aistudio.google.com/docs/pricing#gemini-3.8-flash) · [Project rate limits](https://aistudio.google.com/docs/rate-limits)

## Reproduce or roll back

From `backend`, run the benchmark with a fresh output path for a new 90-request comparison. The manifest is `benchmarks/phase3b1_turns.json`, and request results are local Git-ignored JSONL under `benchmarks/.runs/`.

```powershell
.\.venv-phase2\Scripts\python.exe -m benchmarks.phase3b1_gemini --output benchmarks/.runs/phase3b1-new.jsonl
.\.venv-phase2\Scripts\python.exe -m benchmarks.phase3b1_gemini --interrupt-probe
```

The live probe closed a 3.8 low-thinking stream mid-request and then retrieved the correct prior fact on the next stream through the same Pipecat service. The regression suite tests the effective Gemini settings, shutdown of the interrupted stream, and preservation of the next turn's context.

For a future opt-in trial, set `GEMINI_MODEL=gemini-3.8-flash` and `GEMINI_THINKING_LEVEL=low` in the private backend environment. Use `provider_default` to delegate thinking to Google. To restore the current setup, use `GEMINI_MODEL=gemini-3.5-flash` and remove `GEMINI_THINKING_LEVEL`, then restart FastAPI and verify providers. The current environment already uses that rollback configuration.

The dashboard shows the configured Gemini model, effective thinking level, and the model returned by the latest verification when it differs from the configured alias. Phase 3A and 3B voice settings, provider credentials, and call safety controls stay in place. No telephone call was initiated.

## Implementation and verification

- Gemini settings, Pipecat integration, provider preflight, and the dashboard configuration response were changed in `backend/app/config.py`, `backend/app/voice/pipeline.py`, `backend/app/voice/preflight.py`, and `backend/app/api/conversations.py`. The frontend display lives in `frontend/src/components/ConversationPanel.tsx` and `frontend/src/lib/conversations.ts`.
- `backend/benchmarks/phase3b1_gemini.py` and `backend/benchmarks/phase3b1_turns.json` provide the reproducible runs. `backend/tests/test_gemini_configuration.py` covers settings, preflight, streaming configuration, and cancellation.
- All 94 backend tests passed. The frontend build passed, and lint reported existing component-export warnings. Chromium verified the configured/served model display and thinking labels with dialing mocked.
- FastAPI restarted on port 8000 after the local reservation and Plivo live-call checks passed. The frontend on port 5173 and all four providers were healthy. The new production check returned `gemini-3.6-flash` for the retained `gemini-3.5-flash` setting, with minimal thinking.
