"""Extract operator-supplied documents into reviewable plain text."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from io import BytesIO
from pathlib import Path, PurePosixPath
from typing import Literal
from zipfile import BadZipFile, ZIP_DEFLATED, ZIP_STORED, ZipFile

ResumeFormat = Literal["pdf", "docx"]
RESUME_FILE_BYTES = 10 * 1024 * 1024
RESUME_TEXT_LIMIT = 16_000
RESUME_PREVIEW_LIMIT = 64_000
_DOCX_EXPANDED_BYTES = 40 * 1024 * 1024
_DOCX_PART_BYTES = 12 * 1024 * 1024
_PDF_PAGES = 40
_CONTROL_CHARACTERS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u202a-\u202e\u2066-\u2069]")
_OFFICE_CONTAINER = bytes.fromhex("d0cf11e0a1b11ae1")


class ResumeError(ValueError):
    def __init__(self, message: str, status: int = 422):
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class ResumeExtraction:
    text: str
    format: ResumeFormat
    pages: int | None


def clean_resume_text(text: str) -> str:
    text = _CONTROL_CHARACTERS.sub("", text.replace("\r\n", "\n").replace("\r", "\n"))
    return "\n".join(line.rstrip() for line in text.split("\n")).strip()


def _join_text(parts: Iterator[str], separator: str) -> str:
    items = []
    length = 0
    for part in parts:
        if part:
            length += len(part) + (len(separator) if items else 0)
            if length > RESUME_PREVIEW_LIMIT:
                raise ResumeError("The document contains too much text to review. Upload a shorter resume or paste the relevant text.")
            items.append(part)
    return separator.join(items)


def _pdf_text(payload: bytes) -> ResumeExtraction:
    import pymupdf

    try:
        with pymupdf.open(stream=payload, filetype="pdf") as document:
            if document.needs_pass or document.is_encrypted:
                raise ResumeError("This PDF is password protected. Upload an unlocked copy.")
            if not document.is_pdf or document.is_repaired:
                raise ResumeError("This PDF is damaged. Export it again and upload a new copy.")
            if document.page_count > _PDF_PAGES:
                raise ResumeError(f"A PDF resume can contain up to {_PDF_PAGES} pages.")
            scans = []

            def pages() -> Iterator[str]:
                for page in document:
                    text = clean_resume_text(page.get_text("text", sort=True))
                    words = len(re.findall(r"[^\W_]+", text))
                    if words < 20:
                        images = page.get_image_info()
                        coverage = sum((pymupdf.Rect(image["bbox"]) & page.rect).get_area() for image in images)
                        if images and (words == 0 or coverage >= page.rect.get_area() * .5):
                            scans.append(str(page.number + 1))
                    yield text

            text = _join_text(pages(), "\n\n")
            if scans:
                raise ResumeError(f"PDF page(s) {', '.join(scans)} appear to be scanned and require OCR. Upload a searchable PDF or paste the resume text.")
            return ResumeExtraction(text, "pdf", document.page_count)
    except (pymupdf.FileDataError, RuntimeError, ValueError) as exc:
        if isinstance(exc, ResumeError):
            raise
        raise ResumeError("This PDF is damaged or cannot be read. Export it again and upload a new copy.") from exc


def _check_docx_archive(payload: bytes) -> None:
    with ZipFile(BytesIO(payload)) as archive:
        entries = archive.infolist()
        names = {part.filename for part in entries}
        if (len(entries) > 256 or any(part.file_size > _DOCX_PART_BYTES for part in entries)
                or sum(part.file_size for part in entries) > _DOCX_EXPANDED_BYTES):
            raise ResumeError("The DOCX package expands beyond the extraction limit. Upload a smaller copy.")
        if len(entries) != len(names) or not {"[Content_Types].xml", "word/document.xml"} <= names:
            raise ResumeError("This file is not a readable Word DOCX document.")
        for part in entries:
            name = part.filename
            if (part.flag_bits & 1 or part.compress_type not in {ZIP_STORED, ZIP_DEFLATED}
                    or name.startswith("/") or "\\" in name or ".." in PurePosixPath(name).parts
                    or name.lower().endswith("vbaproject.bin")):
                raise ResumeError("This DOCX contains an unsupported or protected document feature.")
            if name.endswith((".xml", ".rels")):
                xml = archive.read(part).replace(b"\x00", b"")
                if b"<!DOCTYPE" in xml or b"<!ENTITY" in xml:
                    raise ResumeError("This DOCX contains unsupported XML declarations. Export it again as a standard DOCX.")


def _docx_text(payload: bytes) -> ResumeExtraction:
    from docx import Document
    from docx.oxml.exceptions import InvalidXmlError
    from docx.text.paragraph import Paragraph
    from lxml.etree import XMLSyntaxError

    try:
        _check_docx_archive(payload)
        document = Document(BytesIO(payload))

        def lines(container, depth: int = 0) -> Iterator[str]:
            if depth > 8:
                raise ResumeError("The DOCX contains deeply nested tables. Flatten the tables or paste the resume text.")
            for block in container.iter_inner_content():
                if isinstance(block, Paragraph):
                    yield clean_resume_text(block.text)
                    continue
                seen_cells = set()
                for row in block.rows:
                    values = []
                    for cell in row.cells:
                        if cell._tc not in seen_cells:
                            seen_cells.add(cell._tc)
                            values.append(_join_text(lines(cell, depth + 1), " / "))
                    if any(values):
                        yield "\t".join(values)

        def content() -> Iterator[str]:
            for section in document.sections:
                if not section.header.is_linked_to_previous:
                    yield from lines(section.header)
            yield from lines(document)
            for section in document.sections:
                if not section.footer.is_linked_to_previous:
                    yield from lines(section.footer)

        return ResumeExtraction(_join_text(content(), "\n"), "docx", None)
    except (BadZipFile, InvalidXmlError, KeyError, RuntimeError, ValueError, XMLSyntaxError) as exc:
        if isinstance(exc, ResumeError):
            raise
        raise ResumeError("This DOCX is damaged or cannot be read. Save it again as a standard Word DOCX.") from exc


def extract_resume(payload: bytes, kind: ResumeFormat) -> ResumeExtraction:
    if not payload:
        raise ResumeError("The selected file is empty.")
    if len(payload) > RESUME_FILE_BYTES:
        raise ResumeError("The resume must be 10 MB or smaller.", 413)
    if kind == "pdf" and payload.startswith(b"%PDF-"):
        result = _pdf_text(payload)
    elif kind == "docx" and payload.startswith(b"PK\x03\x04"):
        result = _docx_text(payload)
    elif kind == "docx" and payload.startswith(_OFFICE_CONTAINER):
        raise ResumeError("This Word file may be password protected or in the older DOC format. Upload an unlocked DOCX.")
    else:
        raise ResumeError("The file contents do not match the selected PDF or DOCX format.", 415)
    if not any(char.isalnum() for char in result.text):
        raise ResumeError("No readable resume text was found. Upload a text-based file or paste the resume text.")
    return result


def extract_resume_in_worker(payload: bytes, kind: ResumeFormat) -> ResumeExtraction:
    # Do not pass the server's environment or document filenames to the parser.
    worker_env = {key: os.environ[key] for key in ("SystemRoot", "WINDIR", "TEMP", "TMP") if key in os.environ}
    try:
        result = subprocess.run(
            [sys.executable, "-E", "-s", "-m", "app.services.resume_extraction", kind],
            cwd=Path(__file__).resolve().parents[2], env=worker_env, input=payload,
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=12, check=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        response = json.loads(result.stdout)
    except subprocess.TimeoutExpired as exc:
        raise ResumeError("Resume extraction took too long. Try a smaller file or paste the text.") from exc
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        raise ResumeError("The resume could not be safely extracted. Try exporting a new copy or paste the text.") from exc
    if "error" in response:
        raise ResumeError(response["error"], response["status"])
    return ResumeExtraction(**response)


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in {"pdf", "docx"}:
        raise SystemExit(2)
    try:
        response = asdict(extract_resume(sys.stdin.buffer.read(RESUME_FILE_BYTES + 1), sys.argv[1]))
    except ResumeError as exc:
        response = {"error": str(exc), "status": exc.status}
    print(json.dumps(response, ensure_ascii=True))
