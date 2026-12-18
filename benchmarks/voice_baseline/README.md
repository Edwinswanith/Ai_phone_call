# AiraLexo voice baseline

This harness replays a synthetic caller through the existing FastAPI Plivo media handler. Real-provider runs keep the same STT, Gemini and Flux adapters and use a local Plivo peer for transport. The peer clocks customer audio independently of Aira playback, including during an interruption. Its timestamps describe the local playback simulation.

## Offline preparation

Run from the project root in PowerShell.

```powershell
./backend/.venv-phase2/Scripts/python.exe benchmarks/voice_baseline/run.py prepare
./backend/.venv-phase2/Scripts/python.exe -m pytest -q -p no:cacheprovider benchmarks/voice_baseline/tests
Push-Location backend
./.venv-phase2/Scripts/python.exe -m pytest -q -p no:cacheprovider
Pop-Location
```

The 89 ready-to-use WAVs and their reference text, sample boundaries and hashes are in [audio_fixtures](audio_fixtures/manifest.json). Use those exact WAVs for future comparisons. If regeneration is necessary, Windows uses the local Microsoft Heera `en-IN` voice. Tamil uses eSpeak NG `ta`. The Windows voice needs access to the machine's speech service. The project's local Ubuntu package extraction can supply eSpeak when a Windows executable is unavailable.

```powershell
./backend/.venv-phase2/Scripts/python.exe benchmarks/voice_baseline/run.py fixtures --wsl-espeak-root /mnt/d/Ai_Calling/backend/.venv-phase2/preflight-tools/espeak-linux/root
```

With a working native eSpeak, pass `--espeak PATH` instead of `--wsl-espeak-root`. Use `--english windows-en-IN` to select the recorded Indian English source on Windows. Regenerating may change the bytes, so review the new manifest and regenerate stage plans.

## Execute after approval

The smoke stage runs five core scenarios. The core stage runs the 20-case comparison, extended adds 10 scenarios, and repeat runs the scheduled interruption offsets with controlled network profiles. Use a fresh approval for the stage you intend to execute. Compare standard-path results only with the same stage and fixture hashes.

```powershell
./backend/.venv-phase2/Scripts/python.exe benchmarks/voice_baseline/run.py plan --stage smoke
./backend/.venv-phase2/Scripts/python.exe benchmarks/voice_baseline/run.py run --stage smoke --approve 8a78328d8ee5b532 --max-usd 4.04 --max-minutes 15
```

The plan identifier binds the source and configuration, fixtures, rubric, rates and stage. Use the identifier from your current reviewed plan if it differs from this example. The command stops at the configured execution limit, conservative budget reservation, or a recorded critical error. No real telephone network request is part of the benchmark. The production dashboard and data are separate from the synthetic session store.

## Review results

Open [the local HTML report](reports/VOICE_BASELINE_REPORT.html). For a real run, it has audio players, reference and actual transcripts, exact authorized model input and output, timings, interruption details and failure evidence. Completed and cancelled replies are separate. The stereo production recording contains incoming and transmitted audio. The separate simulated assistant track contains audio played by the local telephone peer. Keep generated files on the local filesystem.

Give each run a score from 0 to 4 for relevance, intent and naturalness. In each run, check whether Aira follows the latest question, preserves corrections, recalls list changes, avoids invented live facts, and keeps the requested language. Listen for understandable pacing and a clean yield at interruption. For the fact checks marked as requiring exclusion review, use true only when the final answer excludes the removed item. An explicit statement that the caller removed the item is acceptable.

```json
{
  "01-example-normal": {
    "relevance": 3,
    "intent": 4,
    "naturalness": 3,
    "facts": {"final-list": true}
  }
}
```

The key is the run ID shown in the report. Save your grades in a local JSON file and regenerate the same run's report.

```powershell
./backend/.venv-phase2/Scripts/python.exe benchmarks/voice_baseline/run.py report --result PATH_TO_RUN_JSON --human-review PATH_TO_REVIEW_JSON
```

Use [the audit](VOICE_BASELINE_AUDIT.md) for the configuration, evidence and scoring limits. [The rubric](scoring_rubric.json) defines the weights and critical failures.
