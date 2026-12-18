"""Prepare equivalent local resumes and exercise the protected ingestion route."""

from __future__ import annotations

import json
import re
from importlib.metadata import version
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from textwrap import wrap
from time import perf_counter

import httpx
import pymupdf
from docx import Document
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.services.resume_extraction import clean_resume_text
from app.voice.interview import InterviewRequest, InterviewState
from benchmarks.layer_audit.evidence import digest, read_json
from benchmarks.layer_audit.local import PRIVATE, private_root, write_json

PACK = "sana-phase20-resumes-v1"
FORMATS = {"sana-ai-ml": "pdf", "sana-full-stack": "docx", "sana-backend": "paste"}
_TOKEN = "local-synthetic-sana-resume-audit-operator"
_REFERENCE = "Interview reference data (JSON):\n"


def canonical(text: str) -> str:
    return " ".join(text.split())


def make_pdf(text: str) -> bytes:
    lines = [line for paragraph in text.splitlines()
             for line in wrap(canonical(paragraph), width=74, break_long_words=False)]
    split = (len(lines) + 1) // 2
    with pymupdf.open() as document:
        for page_lines in (lines[:split], lines[split:]):
            page = document.new_page()
            page.insert_text((45, 55), "\n".join(page_lines), fontsize=11)
        return document.tobytes()


def make_docx(text: str) -> bytes:
    sentences = re.split(r"(?<=[.!?])\s+", canonical(text))
    document = Document()
    document.add_paragraph(sentences[0])
    table = document.add_table(rows=0, cols=1)
    for sentence in sentences[1:]:
        table.add_row().cells[0].text = sentence
    with BytesIO() as output:
        document.save(output)
        return output.getvalue()


def prepare_resumes(catalog: list[dict], *, pack_name: str = PACK) -> Path:
    root = private_root()
    pack = root / pack_name
    if pack.exists():
        return pack
    with TemporaryDirectory(dir=root) as work:
        temporary = Path(work) / pack_name
        temporary.mkdir()
        entries = {}
        for case in catalog:
            name = case["id"]
            kind = FORMATS[name]
            text = case["interview"]["resume_text"]
            payload = make_pdf(text) if kind == "pdf" else make_docx(text) if kind == "docx" else text.encode("utf-8")
            filename = f"{name}.{kind if kind != 'paste' else 'txt'}"
            path = temporary / filename
            path.write_bytes(payload)
            entries[name] = {"format": kind, "file": filename, "sha256": digest(path),
                             "expected_text": canonical(text)}
        write_json(temporary / "manifest.json", {"entries": entries}, exclusive=True)
        temporary.rename(pack)
    return pack


def ingest_resumes(catalog: list[dict], *, pack_name: str = PACK, confirm_contacts: bool = False) -> tuple[dict, list[dict]]:
    pack = PRIVATE / pack_name
    entries = read_json(pack / "manifest.json")["entries"]
    if set(entries) != {case["id"] for case in catalog}:
        raise ValueError("The frozen resume fixture set does not match the interview profiles.")
    timings = []

    def no_network(_request):
        raise AssertionError("The resume preflight must stay local.")

    with TemporaryDirectory(dir=PRIVATE) as work:
        scratch = Path(work)
        local = Settings(_env_file=None, live_calls_enabled=False, sana_live_enabled=False,
                         conversation_operator_token=_TOKEN, conversation_session_db=scratch / "sessions.sqlite3",
                         authorized_recipients_db=scratch / "recipients.sqlite3", recordings_dir=scratch / "recordings")
        with TestClient(create_app(local, httpx.MockTransport(no_network))) as client:
            for case in catalog:
                name = case["id"]
                item = entries[name]
                kind = FORMATS[name]
                source = pack / f"{name}.{kind if kind != 'paste' else 'txt'}"
                if item["format"] != kind or item["file"] != source.name or digest(source) != item["sha256"]:
                    raise ValueError(f"Resume fixture changed for {name}.")
                payload = source.read_bytes()
                began = perf_counter()
                if kind == "paste":
                    text, pages = clean_resume_text(payload.decode("utf-8")), None
                else:
                    response = client.post("/api/interviews/resume/extract", params={"format": kind}, content=payload,
                                           headers={"Authorization": f"Bearer {_TOKEN}", "Content-Type": "application/octet-stream"})
                    if response.status_code != 200:
                        raise ValueError(f"Resume extraction failed for {name}: {response.json().get('detail')}")
                    loaded = response.json()
                    text, pages = loaded["text"], loaded["pages"]
                    if confirm_contacts:
                        contact = loaded["contacts"]
                        if (contact["name"]["value"] != case["interview"]["candidate_name"]
                                or contact["mobile"]["value"] != "+919000000001"):
                            raise ValueError(f"Synthetic candidate contact evidence changed for {name}.")
                        case["interview"]["phone_confirmed"] = True
                        case["contact_ingestion"] = {"name_status": contact["name"]["status"],
                                                     "mobile_status": contact["mobile"]["status"],
                                                     "synthetic_contact_matches": True, "review_confirmed": True}
                elapsed = (perf_counter() - began) * 1000
                reference = canonical(case["interview"]["resume_text"])
                if canonical(text) != reference or item["expected_text"] != reference:
                    raise ValueError(f"Resume differs from the approved candidate profile for {name}.")
                case["interview"]["resume_text"] = text
                application = InterviewRequest(**case["interview"], to="+919000000001", contact_authorized=True)
                state = InterviewState(application, "AiraLexo", tuple(case["priority_jd"]), 600,
                                       phase="background", identity="confirmed_by_caller", agreement="agreed")
                context = json.loads(state.context(0))
                if (context["resume_claims_untrusted"] != application.resume_text
                        or context["verified_candidate_name"] != application.candidate_name):
                    raise ValueError(f"Resume context or verified identity changed for {name}.")
                timings.append({"case": name, "format": kind, "ingestion_ms": round(elapsed, 2)})
                case["resume_ingestion"] = {"format": kind, "pages": pages, "sha256": item["sha256"],
                                            "characters": len(text), "reference_text_match": True,
                                            "complete_context_match": True, "verified_candidate_name_matches": True}
    return {"pack": pack_name, "manifest_sha256": digest(pack / "manifest.json"),
            "parsers": {name: version(name) for name in ("PyMuPDF", "python-docx")},
            "file_sha256": {name: value["sha256"] for name, value in entries.items()}}, timings


def review_resume_requests(requests: list[dict], application: InterviewRequest) -> dict:
    reviewed, matched = 0, 0
    for request in requests:
        messages = request.get("messages", [])
        if not messages:
            continue
        reviewed += 1
        text = next((message["text"] for message in messages
                     if message.get("role") == "user" and message.get("text", "").startswith(_REFERENCE)), "")
        if not text:
            continue
        try:
            evidence = json.JSONDecoder().raw_decode(text[len(_REFERENCE):])[0]
        except json.JSONDecodeError:
            continue
        matched += (evidence.get("resume_claims_untrusted") == application.resume_text
                    and evidence.get("verified_candidate_name") == application.candidate_name
                    and evidence.get("verified_role") == application.role
                    and evidence.get("job_description_untrusted") == application.job_description[:3800])
    return {"reviewed_requests": reviewed, "matching_requests": matched,
            "status": "unverified" if not reviewed else "pass" if matched == reviewed else "fail"}
