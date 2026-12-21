"""Local documents connector: CV, cover letters, certificates, portfolio, anything.

Drop files in data/sources/documents (subfolders allowed). PDFs are converted by the
pipeline with a vision model, page by page, which keeps multi-column CV layouts in
reading order; DOCX, Markdown and text files are read directly.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from pathlib import Path

from ..knowledge import SourceKind
from . import SourceDocument

log = logging.getLogger(__name__)

SUPPORTED = {".pdf", ".docx", ".md", ".markdown", ".txt"}
PdfConverter = Callable[[Path], Awaitable[str]]

_LETTER_HINTS = ("letter", "lettera", "lettere", "cover", "motivazion", "presentazion", "intent")
_CV_HINTS = ("cv", "resume", "curriculum")


def discover(folder: Path) -> list[Path]:
    if not folder.exists():
        return []
    return sorted(
        p
        for p in folder.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED and not p.name.startswith((".", "~$"))
    )


def kind_hint(relative_path: str) -> SourceKind:
    """First guess from the file name; the pipeline confirms it with the LLM."""
    words = set(re.split(r"[^a-z0-9]+", relative_path.lower()))
    lowered = relative_path.lower()
    if any(h in lowered for h in _LETTER_HINTS):
        return "cover_letter"
    if words & set(_CV_HINTS) or "curriculum" in lowered:
        return "cv"
    return "document"


async def collect_documents(folder: Path, convert_pdf: PdfConverter) -> list[SourceDocument]:
    documents = []
    for path in discover(folder):
        relative = path.relative_to(folder).as_posix()
        document = await load_document(path, convert_pdf, doc_id=f"doc:{relative}", kind=kind_hint(relative))
        if document:
            documents.append(document)
    return documents


async def load_document(
    path: Path, convert_pdf: PdfConverter, doc_id: str, kind: SourceKind
) -> SourceDocument | None:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        markdown = await convert_pdf(path)
    elif suffix == ".docx":
        markdown = docx_to_markdown(path)
    else:
        markdown = path.read_text(encoding="utf-8", errors="replace")
    if not markdown.strip():
        log.warning("documents: %s has no readable text, skipped", path.name)
        return None
    modified = datetime.fromtimestamp(path.stat().st_mtime, tz=UTC).date().isoformat()
    return SourceDocument(
        id=doc_id, kind=kind, title=path.stem, markdown=markdown, updated_at=modified, file=path
    )


def render_pdf_pages(path: Path, dpi: int = 170) -> list[bytes]:
    import pymupdf

    with pymupdf.open(path) as pdf:
        return [page.get_pixmap(dpi=dpi).tobytes("png") for page in pdf]


def pdf_text(path: Path) -> str:
    """Raw text layer, used only for --dry-run previews (column order may be wrong)."""
    import pymupdf

    with pymupdf.open(path) as pdf:
        return "\n\n".join(page.get_text() for page in pdf)


def docx_to_markdown(path: Path) -> str:
    from docx import Document
    from docx.table import Table

    lines: list[str] = []
    for block in Document(str(path)).iter_inner_content():
        if isinstance(block, Table):
            rows = [[cell.text.strip().replace("\n", " ") for cell in row.cells] for row in block.rows]
            if rows:
                lines += ["| " + " | ".join(rows[0]) + " |", "|" + " --- |" * len(rows[0])]
                lines += ["| " + " | ".join(r) + " |" for r in rows[1:]]
                lines.append("")
            continue
        text = block.text.strip()
        if not text:
            lines.append("")
            continue
        style = (block.style.name if block.style is not None else "").lower()
        heading = re.match(r"heading (\d)", style)
        if style == "title":
            lines.append(f"# {text}")
        elif heading:
            lines.append("#" * min(int(heading.group(1)) + 1, 4) + f" {text}")
        elif "list" in style:
            lines.append(f"- {text}")
        else:
            lines.append(text)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
