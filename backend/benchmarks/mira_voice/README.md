# Mira: real-voice checks

## Which of the three Gemini voices?

`compare.py` gives the same 21 invented lines ([manifest.json](manifest.json)) to `gemini-3.1-flash-tts-preview`, `gemini-3.8-flash-tts` and `gemini-3.8-flash-lite-tts`, all with stock Callirrhoe. It uses Mira's own request, streaming and telephone conversion code, and no backup voice. Run it from `backend/`:

```powershell
$py = "..\..\backend\.venv-phase2\Scripts\python.exe"
& $py -B -m benchmarks.mira_voice.compare                                                  # lines and price. Sends nothing
& $py -B -m benchmarks.mira_voice.compare rehearse --out benchmarks\.runs\tts_rehearsal     # test tones. Sends nothing
& $py -B -m benchmarks.mira_voice.compare run --approve PLAN --rupees LIMIT --out benchmarks\.runs\tts_compare --reference sample.wav   # spends money, after approval only
Start-Process benchmarks\.runs\tts_compare\listen\listen.html
& $py -B -m benchmarks.mira_voice.compare reveal --out benchmarks\.runs\tts_compare --scores scores.csv
```

- Add `--pilot` for three lines (nine requests). A later full run in the same folder continues and pays for nothing twice.
- `listen/` holds the blind page. Do not open `sealed/` before the scores are saved: it holds the answer key, the times and the costs.
- A failed or slow request is never repeated. A model that refuses a request is not asked again in that folder.
- All three are asked for a subtle Chennai accent: 3.1 in its written directions, and the 3.8 models in Google's separate style field, followed by the feeling. Google advises against a permanent accent in that field, so whether it works is something to listen for.

## One voice only

`callirrhoe.py` speaks invented lines only. Without `--run-approved` it prints the plan and price and sends nothing. Each line is saved twice: `original_24khz` is Google's own sound, and `telephone_8khz` has passed through 8 kHz mu-law, as on a telephone.

| Scenario | Caller says | How to check | Good | Bad |
| --- | --- | --- | --- | --- |
| A Gentle concern | "My daughter has been crying since last night. I'm really worried." | Script, then a call | Softer and caring, still quick | Dramatic or tearful |
| B Light amusement | "I think my office chair is trying to kill me. My back hurts every day." | Script, then a call | A small smile in the voice | Forced or loud laughter |
| C Reassurance | "I don't want to give my name right now." | Script, then a call | Relaxed, no pressure | Cold or scripted |
| D Availability and readback | "Tomorrow morning, any time?" | Script, then a call | Every name, date and time is clear | A changed, skipped or rushed time |
| E Emergency | "My father has severe chest pain right now." | Script, then a call | Calm, firm and clear | Cheerful or panicked |
| F Interruption | Talk over Mira while she reads out times | Script for stopping time, call for the feel | She stops at once and old words never return | Leftover words |
| G Provider failure | Any sentence | Offline tests only: `tests/test_mira_callirrhoe_phone.py` | Priya says the same words once | Silence or a repeated sentence |

For every line, also check: same woman each time, natural Indian English with a light Chennai sound, no direction or feeling read aloud, no clipped first or last word.

Use an invented name and complaint in any call. After a call, `call.json` shows `voice_fallback` under `errors` if Priya took over, and `conversation.json` has `voice_first_sound_ms` for each reply. Add `speech_end_to_reply_ms` for the caller's wait inside Mira's server. The telephone network adds more.
