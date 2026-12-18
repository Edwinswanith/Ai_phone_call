# Phase 4.1 Voice Audit

Run these commands from the repository root in PowerShell with the installed Phase 2 environment.

```powershell
.\backend\.venv-phase2\Scripts\python.exe -X utf8 -m benchmarks.layer_audit.run plan
.\backend\.venv-phase2\Scripts\python.exe -X utf8 -m benchmarks.layer_audit.run report --run <before-or-after-run>
.\backend\.venv-phase2\Scripts\python.exe -X utf8 -m pytest -o pythonpath=backend benchmarks/layer_audit/tests benchmarks/voice_baseline/tests benchmarks/voice_lab/tests
```

The audit uses the signed local media simulator, the production cascade, and a separate PowerShell process. The executable provider runs require the exact approval ID and the approved `--max-usd` limit. Each plan ID has one execution receipt. Keep the pinned baseline and its receipt for the comparison.

```powershell
.\backend\.venv-phase2\Scripts\python.exe -X utf8 -m benchmarks.layer_audit.run run-baseline --approve <plan-id> --max-usd <amount> --include-authorized-caller-replay
.\backend\.venv-phase2\Scripts\python.exe -X utf8 -m benchmarks.layer_audit.run plan-candidate --before <before-run>
.\backend\.venv-phase2\Scripts\python.exe -X utf8 -m benchmarks.layer_audit.run run-candidate --before <before-run> --approve <separate-plan-id> --max-usd <amount>
```

Use only the exact amount and scope authorized for each run. The comparison uses the same three synthetic conversations and 21 text inputs. The historical experiment replays the authorized caller channel only. Stop a running audit before its next phase by creating a file named `stop` inside its run folder.

Open `LAYER_AUDIT_INTERACTIVE.html` from the private run folder. Keep the HTML, raw audio, exact messages, and transcripts under `_local/`, where explicit Windows access rules restrict them to the operator and audit process. Use the `expired` subcommand to list artifacts older than seven days. Use `delete <run> --confirm-delete <run>` to remove a specific run after review.

## Opening-context rollout and rollback

The paired worker enables the candidate in its own settings object. `CASCADE_OPENING_CONTEXT_ENABLED` defaults to `false`. After separately authorizing a rollout, set it to `true` for the FastAPI process and restart normally. Set it back to `false` and restart to restore the prior cascade prompt and per-turn state payload. General prompt profiles and Gemini Live use the existing prompt path.

## Phase 4.2 focused text evaluation

Run `plan-focused-text` to assemble and cap the exact synthetic requests using the installed production prompt builder. After approving that plan ID and amount, run `run-focused-text --approve <plan-id> --max-usd <amount>`. The candidate is enabled in the evaluator only. Review the 20 captured responses against the fixture criteria in `FOCUSED_TEXT_RESULTS.md` before considering a separate voice benchmark. See [Phase 4.2 findings and checks](PHASE_4_2.md).

## Phase 4.2B refinement evaluation

Use `plan-refinement-text` to price the archived development cases, four exact repeats and the separate held-out set. The plan freezes the acceptance criteria and rendered request digests. Use `run-refinement-text --approve <plan-id> --max-usd <amount>` after approval of that scope. See [Phase 4.2B findings and checks](PHASE_4_2B.md).
