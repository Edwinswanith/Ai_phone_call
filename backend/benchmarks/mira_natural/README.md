# Mira: natural conversation check

Replays the same made-up phone calls through two versions of Mira and compares what she says, what she does, and how long the code takes. It uses a scripted model, a fake voice and an in-memory clinic, and it blocks outside connections. It never places a call.

Run from `backend/`:

```powershell
$py = "..\..\backend\.venv-phase2\Scripts\python.exe"
& $py -B -m benchmarks.mira_natural.run --baseline HEAD                      # words, actions, request counts
& $py -B -m benchmarks.mira_natural.run --baseline HEAD --latency 100        # alternating timed pairs
& $py -B -m benchmarks.mira_natural.run --baseline HEAD --sheet sheet.md     # blinded sheet for people to rate; key saved beside it
& $py -B -m benchmarks.mira_natural.run --baseline HEAD --repairs            # the seven corrections of 30 December 2026, counted apart. Works with --latency too
& $py -B -m benchmarks.mira_natural.run --baseline HEAD --edge-cases         # the three corrections after those: past times, asking or refusing, notes without words
```

`--baseline` takes a git revision, or a folder that holds `app/` and `tests/`. Once this work is committed, use the commit before it instead of `HEAD`.

## What it cannot tell you

- The model's lines are scripted, so it does not show how the real model words a reply.
- The times cover this application's code only, not speech recognition, the model, the voice or the phone network.
- It does not judge how the voice sounds.

## Checks that still need people or paid services

1. **Real model wording.** `--real-model` prints the cost and stops. Add `--run-approved` only after the spend is approved.
2. **Blinded rating.** Give `sheet.md` to a few Indian English speakers without the key. Ask which version of each pair sounds more like a hospital receptionist.
3. **Real voice.** With approval for a test call, listen for tone, pauses, interruptions and the full booking readback.

## Comparing prompts on the real Gemini

`real.py` sends twelve calls to Gemini for any number of versions, and stops before the budget is passed. Without `--run-approved` it is a free rehearsal. It runs the real ElevenLabs adapter against a stand-in, so it shows the exact bracket and buys no audio. Results: [RESULTS_2026-12-30.md](RESULTS_2026-12-30.md).

## Undoing the wording only

- Style instructions: restore the style section in `app/voice/mira_prompt.py`.
- Fixed questions: restore `RANGE_QUESTION`, `WHICH_SUITS` and the quick-step wording in `app/voice/mira_phone_identity.py`. Keep `OR_ANOTHER_TIME`, which accepts both the old and new question.

Leave `app/voice/mira_dialogue.py`, `_meant`, `speaking` and `played` in place. They stop Mira from reading back a time the caller did not choose. `tests/test_mira_natural_conversation.py` covers them.
