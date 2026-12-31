"""A blind comparison of three Gemini voices for Mira, with invented lines. It never places a call and never opens a database.

    python -m benchmarks.mira_voice.compare                                      the plan and its price. Sends nothing
    python -m benchmarks.mira_voice.compare rehearse --out folder                the whole run with scripted sound. Sends nothing
    python -m benchmarks.mira_voice.compare run --approve PLAN --rupees N --out folder [--pilot]     spends money
    python -m benchmarks.mira_voice.compare reveal --out folder --scores scores.csv                  opens the answer key

It uses Mira's own request builder, streaming, conversion and 2.5-second limit. No other voice can stand in: a failed sample stays failed.
"""

import argparse
import asyncio
import csv
import hashlib
import html
import json
import math
import random
import shutil
import statistics
import sys
import wave
from contextlib import aclosing
from itertools import permutations
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

from google.genai import types
from pipecat.audio.g711 import pcm_to_ulaw, ulaw_to_pcm

from app.config import Settings
from app.voice.deepgram_speech import render_speech
from app.voice.mira_delivery import as_spoken
from app.voice.mira_expressive import feeling_note
from app.voice.mira_gemini_speech import NEUTRAL, SAMPLE_RATE, GeminiSpeech, speech_request, spoken_words
from app.voice.mira_providers import SPEECH_RATES, MiraProviderError, ProviderUsage, gemini_client, speech_rates
from app.voice.mira_voice import pcm_onset
from benchmarks.mira_voice.callirrhoe import Nobody, save

FOLDER = Path(__file__).parent
MODELS = tuple(SPEECH_RATES)
PILOT = ("05", "13", "16")
SEED = 20261230
RUPEES = 95  # Assumed for one dollar, rounded up.
PRICES = "https://ai.google.dev/gemini-api/docs/pricing, read on 30 December 2026"
PAUSE_SECONDS = 2  # The models take turns, so each one gets a request about every ten seconds, as on a call.
RUNAWAY_SECONDS = 30  # The longest line needs about 13. Stop paying attention to a voice that never ends.
REFUSED = {400, 401, 403, 404}  # Asking again would not help.
SCORES = {"natural": "Sounds natural", "similar": "Like the Callirrhoe reference", "accent": "Subtle Chennai accent",
          "emotion": "Right feeling", "pronunciation": "Pronunciation", "clarity": "Clear on the phone"}
PROBLEMS = ["wrong word", "wrong name", "wrong date or time", "read an instruction aloud", "cut off"]


# ------------------------------------------------------------ The plan

def cases() -> list[dict]:
    rows = json.loads((FOLDER / "manifest.json").read_text("utf-8"))["cases"]
    for row in rows:
        row["spoken"] = render_speech(spoken_words(as_spoken(row["text"])))
        row["effective"] = feeling_note(row["feeling"]) if row["kind"] == "reply" else ""  # The same rule as on the phone.
    return rows


def voice(base: Settings, model: str) -> Settings:
    """Only this process sees these choices. The phone keeps its own."""
    return base.model_copy(update={
        "mira_gemini_tts_model": model, "mira_gemini_tts_voice": "Callirrhoe", "mira_gemini_tts_language": "en-IN",
        "mira_gemini_tts_accent": "subtle Chennai accent", "mira_gemini_tts_first_audio_seconds": 2.5})


def fingerprint(base: Settings, case: dict, model: str) -> str:
    request = speech_request(voice(base, model), case["spoken"], case["effective"])
    parts = request["contents"] if isinstance(request["contents"], str) else [part.model_dump(mode="json", exclude_none=True) for part in request["contents"]]
    text = json.dumps([model, parts, request["config"].model_dump(mode="json", exclude_none=True)], sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def schedule(rows: list[dict]) -> list[tuple[dict, str]]:
    """Each line goes to all three models one after another. Every model is first, second and third equally often."""
    dice, orders = random.Random(SEED), list(permutations(MODELS))
    blocks = []
    while len(blocks) * 6 < len(rows) - 3:
        blocks.append(dice.sample(orders, 6))
    turning = [MODELS[index:] + MODELS[:index] for index in range(3)]
    order = [one for block in blocks for one in block] + dice.sample(turning, 3)
    return [(row, model) for row, line in zip(rows, order[-len(rows):]) for model in line]


def tokens(base: Settings, case: dict, model: str) -> tuple[float, float]:
    """Text and audio tokens, from what the 21 requests of 30 December 2026 used."""
    contents = speech_request(voice(base, model), case["spoken"], case["effective"])["contents"]
    text = len(contents) if isinstance(contents, str) else len(case["spoken"]) + len(contents[0].parts[0].speech_metadata.style)
    return text / 3, (len(case["spoken"]) / 11.5 + .6) * 25


def price(used: tuple[float, float], model: str, year: int | None = None) -> float:
    return sum(amount * rate for amount, rate in zip(used, speech_rates(model, year))) / 1e6 * RUPEES


def plan_id(base: Settings, rows: list[dict]) -> str:
    return hashlib.sha256("".join(fingerprint(base, row, model) for row, model in schedule(rows)).encode()).hexdigest()[:10]


def show_plan(base: Settings) -> None:
    rows = cases()
    print(f"Plan {plan_id(base, rows)}: {len(rows)} lines x {len(MODELS)} models = {len(rows) * len(MODELS)} requests. Voice Callirrhoe, en-IN. Seed {SEED}.\n")
    for row in rows:
        print(f"{row['id']} {row['group']:<16} [{row['effective'] or NEUTRAL}] {row['spoken']}")
    print(f"\nPrices: {PRICES}. One dollar is taken as Rs {RUPEES}. Styling text and sound are both counted.")
    print(f"{'Model':<30}{'text tokens':>12}{'audio tokens':>14}{'Rs in 2026':>12}{'Rs from 1 Jan':>15}")
    for name, chosen in (("all 63", rows), ("pilot 9", [row for row in rows if row["id"] in PILOT])):
        total = [0.0, 0.0]
        for model in MODELS:
            used = [tokens(base, row, model) for row in chosen]
            costs = [sum(price(one, model, year) for one in used) for year in (2026, 2027)]
            total = [a + b for a, b in zip(total, costs)]
            print(f"{model:<30}{sum(one[0] for one in used):>12.0f}{sum(one[1] for one in used):>14.0f}{costs[0]:>12.2f}{costs[1]:>15.2f}")
        print(f"{'Total, ' + name:<56}{total[0]:>12.2f}{total[1]:>15.2f}")
        print(f"{'Careful total, twice as much':<56}{2 * total[0]:>12.2f}{2 * total[1]:>15.2f}   proposed limit Rs {math.ceil(2 * total[1] / 5) * 5}\n")
    print("Uncertain: Google does not publish audio tokens a second for 3.1, and the length of each reading varies. Google has no spending\n"
          "limit for one request, so this program keeps twice the likely price aside before each one and stops reading after 30 seconds of sound.")


# ------------------------------------------------------------ The run

class Tap:
    """Google's client, with a copy of the original sound and the moment that it began to arrive."""

    def __init__(self, models, secret: str = ""):
        self.models, self.secret = models, secret
        self.reset()

    def reset(self) -> None:
        self.sound, self.first, self.code, self.message, self.finish = b"", None, None, None, None

    def _note(self, error: Exception) -> None:
        self.code = getattr(error, "code", None)
        text = str(getattr(error, "message", "") or error or type(error).__name__)
        self.message = " ".join((text.replace(self.secret, "[key]") if self.secret else text).split())[:300]

    async def generate_content_stream(self, **request):
        self.reset()
        try:
            stream = await self.models.generate_content_stream(**request)
        except Exception as error:
            self._note(error)
            raise

        async def copy():
            try:
                async with aclosing(stream):
                    async for response in stream:
                        for candidate in (response.candidates or [])[:1]:
                            self.finish = candidate.finish_reason or self.finish
                            for part in (candidate.content.parts if candidate.content else None) or []:
                                if part.inline_data and part.inline_data.data:
                                    self.first = self.first or perf_counter()
                                    self.sound += part.inline_data.data
                        if len(self.sound) > RUNAWAY_SECONDS * SAMPLE_RATE * 2:
                            raise MiraProviderError("The voice did not stop.")
                        yield response
            except Exception as error:
                self._note(error)
                raise
        return copy()


async def one(tap: Tap, settings: Settings, case: dict) -> tuple[dict, bytes]:
    usage = ProviderUsage()
    speech = GeminiSpeech(settings, usage, Nobody(), tap)
    speech.feeling = case["effective"]
    voiced = ready = None
    phone = b""
    start = perf_counter()
    try:
        async with aclosing(speech.stream(as_spoken(case["text"]))) as stream:
            async for chunk in stream:
                heard = voiced is None and pcm_onset(chunk) is not None
                if heard:
                    voiced = perf_counter()
                phone += pcm_to_ulaw(chunk)
                if heard:
                    ready = perf_counter()
        status = "completed"
    except MiraProviderError:
        late = speech.failure.startswith("TimeoutError") and voiced is None
        status = "timed out" if late else "failed"
    end = perf_counter()

    def ms(moment):
        return round((moment - start) * 1000, 1) if moment else None
    return {"status": status, "failure": speech.failure or None, "code": tap.code, "error": tap.message,
            "finish": getattr(tap.finish, "value", tap.finish),
            "first_bytes_ms": ms(tap.first), "first_voiced_ms": ms(voiced), "phone_packet_ms": ms(ready), "complete_ms": ms(end),
            "deadline_missed": voiced is None or voiced - start > settings.mira_gemini_tts_first_audio_seconds,
            "seconds": round(len(phone) / 8000, 2), "metered": not usage.unmetered_requests,
            "text_tokens": usage.speech_prompt_tokens, "audio_tokens": usage.speech_audio_tokens}, phone


def history(out: Path) -> list[dict]:
    file = out / "sealed" / "events.jsonl"
    return [json.loads(line) for line in file.read_text("utf-8").splitlines()] if file.exists() else []


def results(out: Path) -> list[dict]:
    """One row for each request that was sent. A request without an end was cut off, for example by a closed window."""
    rows = {}
    for event in history(out):
        rows[event["case"], event["model"]] = rows.get((event["case"], event["model"]), {"status": "failed", "failure": "The run stopped here"}) | event
    return list(rows.values())


def spent(rows: list[dict]) -> float:
    return sum(row["rupees"] if row.get("metered") else max(row["reserve"], row.get("rupees") or 0) for row in rows)


def reuse(base: Settings, earlier: Path, out: Path) -> int:
    """Take over finished sounds of an earlier folder, but only where today's request would be exactly the same."""
    if history(out):
        return 0
    same = {(case["id"], model): fingerprint(base, case, model) for case, model in schedule(cases())}
    rows = [row for row in results(earlier) if row["status"] == "completed" and row["fingerprint"] == same.get((row["case"], row["model"]))]
    (out / "sealed" / "sound").mkdir(parents=True, exist_ok=True)
    for row in rows:
        for kind in ("original", "phone"):
            name = f"{row['case']}-{row['model']}-{kind}.wav"
            shutil.copyfile(earlier / "sealed" / "sound" / name, out / "sealed" / "sound" / name)
        with (out / "sealed" / "events.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps(row | {"reused_from": earlier.name}, ensure_ascii=False) + "\n")
    return len(rows)


async def run(base: Settings, models, out: Path, limit: float, *, pilot: bool = False, skip: tuple = (), most: int = 63,
              pause: float = PAUSE_SECONDS) -> str:
    """Send what is still missing. Nothing is ever sent twice, and a failure is never tried again."""
    sealed, plan = out / "sealed", cases()
    sealed.mkdir(parents=True, exist_ok=True)
    jobs = [(case, model) for case, model in schedule(plan) if case["id"] not in skip and (not pilot or case["id"] in PILOT)]
    key = base.gemini_api_key.get_secret_value() if base.gemini_api_key else ""
    tap, seen, why = Tap(models, key), set(), "Finished."
    session, sent = len({event["session"] for event in history(out)}), 0

    def write(event: dict) -> None:
        with (sealed / "events.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps(event, ensure_ascii=False) + "\n")

    for case, model in jobs:
        rows = results(out)
        mark = fingerprint(base, case, model)
        if done := next((row for row in rows if (row["case"], row["model"]) == (case["id"], model)), None):
            if done["fingerprint"] != mark:
                raise SystemExit(f"Line {case['id']} changed since it was recorded. Use a new folder.")
            continue
        mine = [row for row in rows if row["model"] == model and row["session"] == session]
        if any(row.get("code") in REFUSED for row in rows if row["model"] == model) or (
                len(mine) > 1 and all(row["status"] != "completed" for row in mine[-2:])):
            continue  # This model refuses the request, or is down. It stays unavailable.
        reserve = 2 * price(tokens(base, case, model), model)
        if spent(rows) + reserve > limit:
            why = "Stopped before the spending limit."
            break
        if sent >= most:
            why = "Stopped at the limit for requests."
            break
        if seen:
            await asyncio.sleep(pause)
        sent += 1
        name = {"case": case["id"], "model": model, "session": session, "fingerprint": mark, "reserve": round(reserve, 4),
                "warm": model in seen, "first_of_session": not seen}
        write(name)
        row, phone = await one(tap, voice(base, model), case)
        row["rupees"] = round(price((row["text_tokens"], row["audio_tokens"]), model), 4)
        seen.add(model)
        sounds = sealed / "sound"
        if row["status"] == "completed":
            save(sounds / f"{case['id']}-{model}-original.wav", tap.sound[:len(tap.sound) & ~1], SAMPLE_RATE)
            save(sounds / f"{case['id']}-{model}-phone.wav", ulaw_to_pcm(phone), 8000)
        write(name | row)
        print(f"{case['id']} {model:<30} {row['status']:<10} first voice {row['first_voiced_ms']} ms, Rs {row['rupees']}"
              + (f", {row['failure']}: {row['error']}" if row["failure"] else ""), flush=True)
    return why


# ------------------------------------------------------------ What it shows

def timing(values: list[float]) -> str:
    if not values:
        return "none"
    ordered = sorted(values)
    return f"{statistics.median(ordered):.0f} / {ordered[math.ceil(len(ordered) * .95) - 1]:.0f} / {ordered[-1]:.0f} (n={len(ordered)})"


def report(out: Path, why: str = "", *, note: str = "") -> str:
    rows, asked = results(out), len(cases())
    fields = ["case", "model", "session", "warm", "first_of_session", "status", "failure", "code", "error", "finish", "first_bytes_ms", "first_voiced_ms",
              "phone_packet_ms", "complete_ms", "deadline_missed", "seconds", "text_tokens", "audio_tokens", "metered", "rupees", "reserve", "fingerprint"]
    with (out / "sealed" / "requests.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    lines = ["# Three Gemini voices for Mira", "", note or "Real Google sound. No telephone, no caller and no backup voice.", "", why, "",
             "| Model | Asked | Sent | Completed | Failed | Timed out | Not sent | Missed 2.5 s | Rs |", "|---|---|---|---|---|---|---|---|---|"]
    for model in MODELS:
        mine = [row for row in rows if row["model"] == model]
        count = {name: sum(row["status"] == name for row in mine) for name in ("completed", "failed", "timed out")}
        lines.append(f"| {model} | {asked} | {len(mine)} | {count['completed']} | {count['failed']} | {count['timed out']} | {asked - len(mine)} | "
                     f"{sum(row.get('deadline_missed', True) for row in mine)} | {spent(mine):.2f} |")
    lines += ["", "Milliseconds: median / P95 / worst, completed requests only.", "",
              "| Model | First sound bytes | First voice | Phone packet ready | First voice, warm only | Whole reply |", "|---|---|---|---|---|---|"]
    for model in MODELS:
        good = [row for row in rows if row["model"] == model and row["status"] == "completed"]
        cells = [timing([row[name] for row in chosen]) for name, chosen in (
            ("first_bytes_ms", good), ("first_voiced_ms", good), ("phone_packet_ms", good),
            ("first_voiced_ms", [row for row in good if row["warm"]]), ("complete_ms", good))]
        lines.append(f"| {model} | {' | '.join(cells)} |")
    lines += ["", "- A request that timed out took at least 2.5 seconds, so it is not in the times above. Read them with the 'Timed out' column.",
              "- P95 of 21 or fewer samples is only a first impression.",
              "- These are not telephone times, and the missed limits are not a fallback rate for real calls.",
              "- Listening scores are not here until somebody has listened. Run `reveal` for them."]
    lines += [f"- {row['case']} {row['model']}: {row['status']}. {row.get('failure')}. {row.get('error') or ''}" for row in rows if row["status"] != "completed"]
    (out / "sealed" / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return "\n".join(lines)


PAGE = """<!DOCTYPE html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Mira: which voice?</title>
<style>:root{--ink:#1d2733;--soft:#5b6878;--line:#d6dce4;--mark:#0b6e66}*{box-sizing:border-box}body{font:16px/1.5 system-ui,sans-serif;color:var(--ink);background:#fff;max-width:1080px;margin:0 auto;padding:1.5rem 1rem 6rem}
h1{font-size:1.6rem;margin:0 0 .5rem}h2{font-size:1.1rem;margin:0}section{border-top:1px solid var(--line);padding:1.5rem 0}.soft{color:var(--soft)}blockquote{font-size:1.15rem;margin:.4rem 0;padding:0}
.three{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:1.25rem;margin-top:1rem}.clip{border:1px solid var(--line);border-radius:8px;padding:.9rem}.clip h3{margin:0 0 .5rem;font-size:1rem}
audio{width:100%;height:40px}label{display:flex;justify-content:space-between;align-items:center;gap:.5rem;margin:.35rem 0}select,input[type=text]{font:inherit;padding:.25rem .4rem;border:1px solid #8b97a5;border-radius:5px;background:#fff;color:inherit;max-width:9.5rem}
input[type=text]{max-width:none;width:100%}.bad{display:none}.bad.on{display:block;border-left:3px solid #b3261e;padding-left:.7rem}.bad label{justify-content:flex-start}
nav{position:fixed;inset:auto 0 0 0;background:#fff;border-top:1px solid var(--line);padding:.7rem 1rem;display:flex;gap:1rem;justify-content:center;align-items:center;flex-wrap:wrap}button{font:inherit;padding:.45rem 1rem;border:1px solid var(--mark);border-radius:6px;background:var(--mark);color:#fff;cursor:pointer}button.plain{background:#fff;color:var(--mark)}
:focus-visible{outline:3px solid #f0a500;outline-offset:2px}</style>
<h1>Mira: which voice?</h1><p>__NOTE__</p><p>Each sentence was spoken by three voices. A, B and C are mixed again for every sentence. Listen, then give 1 (poor) to 5 (very good). Leave anything blank if you are not sure. Your scores stay on this computer.</p>
<p class="soft">"Phone" is the sound after telephone conversion on this computer. No call was made.</p><div id="reference"></div><main></main>
<nav><button class="plain" id="quality" aria-pressed="false">Playing: phone</button><span id="done" role="status"></span><button id="export">Save my scores</button></nav>
<script>const data=__DATA__,scores=__SCORES__,problems=__PROBLEMS__,store='mira-voices-'+data.run;let kept={};try{kept=JSON.parse(localStorage.getItem(store)||'{}')}catch(e){}
let quality='phone';const make=(tag,text,parent)=>{const e=document.createElement(tag);if(text)e.textContent=text;if(parent)parent.append(e);return e};
const keep=(id,name,value)=>{(kept[id]??={})[name]=value;try{localStorage.setItem(store,JSON.stringify(kept))}catch(e){}count()};
const total=data.cases.reduce((n,c)=>n+c.clips.filter(x=>x.there).length,0);const count=()=>{const n=Object.values(kept).filter(x=>Object.values(x).some(Boolean)).length;document.getElementById('done').textContent=n+' of '+total+' voices scored'};
if(data.reference){const box=document.getElementById('reference');make('h2','Reference',box);make('p',data.referenceNote,box);const a=make('audio','',box);a.controls=true;a.src=data.reference}
for(const c of data.cases){const s=make('section','',document.querySelector('main'));make('h2',c.id+'. '+c.group,s);make('div',c.context,s).className='soft';make('blockquote',c.spoken,s);make('div','Feeling: '+c.feeling+(c.keep.length?'. Must be exact: '+c.keep.join(', '):''),s).className='soft';const three=make('div','',s);three.className='three';
for(const x of c.clips){const id=c.id+x.label,box=make('div','',three);box.className='clip';make('h3','Voice '+x.label,box);if(!x.there){make('p','Unavailable. This voice failed here.',box);continue}
const a=make('audio','',box);a.controls=true;a.preload='none';a.dataset.clip='clips/'+c.id+'-'+x.label.toLowerCase()+'-';a.src=a.dataset.clip+'phone.wav';a.setAttribute('aria-label','Sentence '+c.id+', voice '+x.label);
const pick=(name,text,options)=>{const l=make('label',text,box),e=make('select','',l);for(const[o,t]of options){const p=make('option',t,e);p.value=o}e.value=kept[id]?.[name]||'';e.onchange=()=>keep(id,name,e.value);return e};
for(const[name,text]of Object.entries(scores))pick(name,text,[['',''],...[1,2,3,4,5].map(n=>[String(n),String(n)])]);const words=pick('words','Words, names, times',[['',''],['pass','All correct'],['fail','Something wrong']]);
const bad=make('div','',box);bad.className='bad'+(words.value==='fail'?' on':'');words.addEventListener('change',()=>bad.classList.toggle('on',words.value==='fail'));
for(const p of problems){const l=make('label','',bad),e=make('input','',l);e.type='checkbox';l.append(p);e.checked=!!kept[id]?.[p];e.onchange=()=>keep(id,p,e.checked?'yes':'')}
const l=make('label','',box),t=make('input','',l);t.type='text';t.placeholder='Note';t.setAttribute('aria-label','Note');t.value=kept[id]?.note||'';t.onchange=()=>keep(id,'note',t.value)}}
document.addEventListener('play',e=>{for(const a of document.querySelectorAll('audio'))if(a!==e.target)a.pause()},true);
document.getElementById('quality').onclick=e=>{quality=quality==='phone'?'original':'phone';e.target.textContent='Playing: '+quality;e.target.setAttribute('aria-pressed',quality!=='phone');for(const a of document.querySelectorAll('audio[data-clip]'))a.src=a.dataset.clip+quality+'.wav'};
document.getElementById('export').onclick=()=>{const names=[...Object.keys(scores),'words',...problems,'note'],q=v=>'"'+String(v??'').replaceAll('"','""')+'"';const lines=[['sentence','voice',...names].map(q).join(',')];
for(const c of data.cases)for(const x of c.clips)lines.push([c.id,x.label,...names.map(n=>x.there?kept[c.id+x.label]?.[n]:n==='note'?'unavailable':'')].map(q).join(','));
const a=make('a');a.href=URL.createObjectURL(new Blob(['\\ufeff'+lines.join('\\r\\n')],{type:'text/csv'}));a.download='scores.csv';a.click()};count()</script></html>"""


def build_page(out: Path, *, reference: Path | None = None, note: str = "", pilot: bool = False, skip: tuple = ()) -> Path:
    """The listening page knows only A, B and C. The answer key is beside the results, not here."""
    listen, sealed = out / "listen", out / "sealed"
    shutil.rmtree(listen / "clips", ignore_errors=True)
    (listen / "clips").mkdir(parents=True)
    dice, key, shown = random.Random(f"{SEED}-{out.name}"), {}, []
    for case in cases():
        labels = dict(zip("ABC", dice.sample(MODELS, 3)))
        if case["id"] in skip or (pilot and case["id"] not in PILOT):
            continue
        key[case["id"]], clips = labels, []
        for label, model in labels.items():
            files = {kind: sealed / "sound" / f"{case['id']}-{model}-{kind}.wav" for kind in ("phone", "original")}
            there = all(file.exists() for file in files.values())
            for kind, file in files.items():
                if there:
                    shutil.copyfile(file, listen / "clips" / f"{case['id']}-{label.lower()}-{kind}.wav")
            clips.append({"label": label, "there": there})
        shown.append({"id": case["id"], "group": case["group"], "context": case["context"], "spoken": case["spoken"],
                      "feeling": case["effective"] or NEUTRAL, "keep": case["keep"], "clips": clips})
    data = {"run": out.name, "cases": shown}
    if reference and reference.exists():
        shutil.copyfile(reference, listen / "clips" / "reference.wav")
        data |= {"reference": "clips/reference.wav", "referenceNote": "Your saved Callirrhoe sample. Use it only for the row \"Like the Callirrhoe reference\"."}
    (sealed / "answer_key.json").write_text(json.dumps(key, indent=1), encoding="utf-8")
    page = PAGE.replace("__NOTE__", html.escape(note)).replace("__SCORES__", json.dumps(SCORES)).replace("__PROBLEMS__", json.dumps(PROBLEMS))
    (listen / "listen.html").write_text(page.replace("__DATA__", json.dumps(data).replace("<", "\\u003c")), encoding="utf-8")
    return listen / "listen.html"


def reveal(out: Path, scores: Path) -> str:
    key = json.loads((out / "sealed" / "answer_key.json").read_text("utf-8"))
    with scores.open(encoding="utf-8-sig", newline="") as file:
        rows = [row | {"model": key[row["sentence"]][row["voice"]]} for row in csv.DictReader(file) if row["sentence"] in key]
    lines = ["# Listening scores", "", f"| Model | {' | '.join(SCORES.values())} | Words correct | Words wrong |", "|---" * (len(SCORES) + 3) + "|"]
    for model in MODELS:
        mine = [row for row in rows if row["model"] == model]
        cells = []
        for name in SCORES:
            given = [int(row[name]) for row in mine if row[name]]
            cells.append(f"{statistics.mean(given):.2f} (n={len(given)})" if given else "not scored")
        lines.append(f"| {model} | {' | '.join(cells)} | {sum(row['words'] == 'pass' for row in mine)} | {sum(row['words'] == 'fail' for row in mine)} |")
    lines += [""] + [f"- Sentence {row['sentence']}, {row['model']}: {', '.join(name for name in PROBLEMS if row[name]) or 'something wrong'}. {row['note']}"
                     for row in rows if row["words"] == "fail"]
    (out / "sealed" / "scores.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return "\n".join(lines)


# ------------------------------------------------------------ Commands

def scripted_models():
    """Different tones instead of Google, so that the page and the files can be tried for free."""
    async def generate_content_stream(*, model, contents, config):
        words = contents.rsplit("Transcript:\n", 1)[-1] if isinstance(contents, str) else contents[0].parts[0].text
        size = int(len(words) / 11.5 * SAMPLE_RATE)
        tone = b"".join(int(9000 * math.sin(index * (.04 + .015 * MODELS.index(model)))).to_bytes(2, "little", signed=True) for index in range(size))

        async def audio():
            for start in range(0, len(tone), 9601):  # An odd number, so samples are cut in the middle.
                await asyncio.sleep(0)
                part = types.Part.from_bytes(data=tone[start:start + 9601], mime_type="audio/L16;codec=pcm;rate=24000")
                last = start + 9601 >= len(tone)
                yield types.GenerateContentResponse(candidates=[types.Candidate(content=types.Content(role="model", parts=[part]), finish_reason="STOP" if last else None)],
                                                    usage_metadata={"prompt_token_count": 100, "candidates_token_count": size // 960} if last else None)
        return audio()
    return SimpleNamespace(generate_content_stream=generate_content_stream)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", nargs="?", default="plan", choices=["plan", "rehearse", "run", "reveal"])
    parser.add_argument("--approve", help="the plan name that was approved")
    parser.add_argument("--rupees", type=float, default=0)
    parser.add_argument("--pilot", action="store_true", help="three lines, nine requests")
    parser.add_argument("--requests", type=int, default=63, help="the most requests to send this time")
    parser.add_argument("--skip", nargs="*", default=(), help="lines to leave for later, such as 01 19")
    parser.add_argument("--reuse", type=Path, help="an earlier folder. Only sounds of exactly the same request are taken")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--scores", type=Path)
    parser.add_argument("--reference", type=Path, help="your own Callirrhoe sample, for the listening page")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if args.command != "run":
        from benchmarks.mira_natural.run import refuse_the_network
        refuse_the_network()
    base = Settings(_env_file=None)
    if args.command == "plan":
        show_plan(base)
        return print("\nNothing was sent.")
    if not args.out:
        sys.exit("Give --out.")
    if args.command == "reveal":
        return print(reveal(args.out, args.scores or sys.exit("Give --scores.")))
    if args.command == "rehearse":
        if history(args.out):
            sys.exit("This folder already has a run. Use a new one.")
        note = "REHEARSAL WITH TEST TONES. These are not voices."
        why = asyncio.run(run(base, scripted_models(), args.out, 1000, pilot=args.pilot, pause=0))
    else:
        if args.approve != plan_id(base, cases()) or args.rupees <= 0:
            sys.exit(f"Nothing was sent. This needs --approve {plan_id(base, cases())} and --rupees, only after the spending is approved.")
        from benchmarks.mira_natural.real import only_google
        only_google()
        if args.reuse:
            print(f"Taken from the earlier run: {reuse(base, args.reuse, args.out)}")
        note, settings = "Real voices from Google.", Settings()

        async def real() -> str:
            async with gemini_client(settings) as client:
                return await run(settings, client.models, args.out, args.rupees, pilot=args.pilot, skip=tuple(args.skip), most=args.requests)
        why = asyncio.run(real())
    page = build_page(args.out, reference=args.reference, note=note, pilot=args.pilot, skip=tuple(args.skip))
    print(f"\n{report(args.out, why, note=note)}\n\nListen: {page.resolve()}")


if __name__ == "__main__":
    main()
