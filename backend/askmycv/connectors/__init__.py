"""Source connectors: LinkedIn, GitHub and local documents, all normalized to SourceDocument."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from ..knowledge import SourceKind


class SourceDocument(BaseModel):
    """One source, rendered as Markdown so every connector feeds the same pipeline."""

    id: str
    kind: SourceKind
    title: str
    markdown: str
    url: str | None = None
    updated_at: str | None = None
    meta: dict[str, Any] = Field(default_factory=dict)
    file: Path | None = None
