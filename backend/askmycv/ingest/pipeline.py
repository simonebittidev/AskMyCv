"""Ingestion: LinkedIn + GitHub + local documents -> knowledge bundle.

collect  ->  classify / anonymize / analyse repos  ->  header-aware chunks
         ->  per chunk: contextual summary + strict entity/relation extraction (one structured call)
         ->  entity resolution  ->  contextual embeddings  ->  profile synthesis  ->  bundle.zip

Every LLM call is cached on disk by content hash: re-running after adding one document
only pays for that document.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
from collections.abc import Awaitable, Callable
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Literal, TypeVar

import numpy as np
from pydantic import BaseModel

from ..config import Settings, SourcesConfig
from ..connectors import SourceDocument
from ..connectors.documents import collect_documents, load_document, pdf_text, render_pdf_pages
from ..connectors.github import collect_github
from ..connectors.linkedin import collect_linkedin
from ..knowledge import (
    Bundle,
    Chunk,
    Manifest,
    Profile,
    ProfileCore,
    ProjectCard,
    Source,
    write_bundle,
)
from ..llm import LLM, image_input
from ..ontology import describe
from ..textutils import Section, redact_emails, redact_phone_numbers, split_markdown
from . import prompts
from .resolve import Duplicates, EntityResolver, ExtractedEntity, ExtractedRelation

log = logging.getLogger(__name__)
M = TypeVar("M", bound=BaseModel)

SOURCE_LABELS = {
    "cv": "the CV",
    "linkedin": "the LinkedIn profile",
    "github": "a GitHub repository",
    "cover_letter": "a cover letter",
    "document": "a personal document",
}


class DocumentInfo(BaseModel):
    kind: Literal["cv", "cover_letter", "recommendation_letter", "certificate", "portfolio", "other"]
    title: str
    language: str
    date: str | None
    summary: str


class RepoCard(BaseModel):
    summary: str
    highlights: list[str]
    technologies: list[str]
    category: Literal["ai", "web", "devops", "mobile", "data", "tooling", "other"]
    significance: int


class ChunkAnalysis(BaseModel):
    context: str
    entities: list[ExtractedEntity]
    relations: list[ExtractedRelation]


class DiskCache:
    def __init__(self, root: Path) -> None:
        self.root = root

    @staticmethod
    def key(*parts: Any) -> str:
        return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()

    def get(self, namespace: str, key: str) -> Any | None:
        path = self.root / namespace / f"{key}.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    def put(self, namespace: str, key: str, value: Any) -> None:
        path = self.root / namespace / f"{key}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


class Ingestor:
    def __init__(
        self, settings: Settings, config: SourcesConfig, llm: LLM | None, concurrency: int = 8
    ) -> None:
        self.settings = settings
        self.config = config
        self.llm = llm
        self.cache = DiskCache(settings.cache_dir)
        self.person = config.person
        self.today = date.today().isoformat()
        self._limit = asyncio.Semaphore(concurrency)

    # -- cached LLM calls -------------------------------------------------------

    async def _cached(self, namespace: str, key: str, call: Callable[[], Awaitable[Any]]) -> Any:
        hit = self.cache.get(namespace, key)
        if hit is not None:
            return hit
        async with self._limit:
            value = await call()
        self.cache.put(namespace, key, value)
        return value

    async def _parse(
        self, namespace: str, schema: type[M], instructions: str, text: str, effort: str | None = None
    ) -> M:
        assert self.llm is not None
        llm = self.llm
        key = self.cache.key(namespace, self.settings.azure_openai_deployment, instructions, text)

        async def call() -> dict[str, Any]:
            result = await llm.parse(instructions=instructions, input=text, schema=schema, effort=effort)
            return result.model_dump()

        return schema.model_validate(await self._cached(namespace, key, call))

    async def _text(self, namespace: str, instructions: str, text: str) -> str:
        assert self.llm is not None
        llm = self.llm
        key = self.cache.key(namespace, self.settings.azure_openai_deployment, instructions, text)
        return await self._cached(namespace, key, lambda: llm.text(instructions=instructions, input=text))

    # -- collect ------------------------------------------------------------------

    def _pdf_converter(self, kind: str) -> Callable[[Path], Awaitable[str]]:
        async def convert(path: Path) -> str:
            if self.llm is None:
                return pdf_text(path)
            llm = self.llm
            instructions = prompts.PDF_PAGE.format(kind=kind)

            async def page(png: bytes) -> str:
                key = self.cache.key(
                    "pdf",
                    self.settings.azure_openai_deployment,
                    instructions,
                    hashlib.sha256(png).hexdigest(),
                )
                return await self._cached(
                    "pdf",
                    key,
                    lambda: llm.text(
                        instructions=instructions, input=image_input("Transcribe this page.", png)
                    ),
                )

            pages = await asyncio.gather(*(page(png) for png in render_pdf_pages(path)))
            return "\n\n".join(p.strip() for p in pages)

        return convert

    async def collect(self) -> list[SourceDocument]:
        documents = await collect_documents(
            self.config.documents.path, self._pdf_converter("professional document")
        )
        linkedin, pdfs = await collect_linkedin(
            self.config.linkedin.path, self.settings.linkedin_access_token
        )
        documents += linkedin
        for pdf in pdfs:
            document = await load_document(
                pdf, self._pdf_converter("LinkedIn profile export"), f"linkedin:{pdf.name}", "linkedin"
            )
            if document:
                document.title = "LinkedIn profile"
                documents.append(document)
        if self.config.github:
            documents += await collect_github(self.config.github, self.settings.github_token)
        for document in documents:
            document.markdown = self.redact(document.markdown)
        log.info("collected %d sources", len(documents))
        return documents

    def redact(self, text: str) -> str:
        if self.config.privacy.redact_phone_numbers:
            text = redact_phone_numbers(text)
        if "email" not in self.config.privacy.shareable_contacts:
            text = redact_emails(text)
        return text

    def preview(self, documents: list[SourceDocument]) -> Path:
        """--dry-run: write what would be ingested, for a privacy review before publishing."""
        folder = self.settings.cache_dir / "preview"
        folder.mkdir(parents=True, exist_ok=True)
        for document in documents:
            name = re.sub(r"[^\w.-]+", "_", document.id) + ".md"
            (folder / name).write_text(document.markdown, encoding="utf-8")
            sections = len(split_markdown(document.markdown))
            print(
                f"{document.kind:<13} {len(document.markdown):>7} chars  {sections:>3} chunks  {document.id}"
            )
        return folder

    # -- enrich -------------------------------------------------------------------

    async def classify(self, document: SourceDocument) -> str | None:
        """Local documents: confirm kind and title; anonymize cover letters."""
        info = await self._parse(
            "classify",
            DocumentInfo,
            prompts.CLASSIFY_DOCUMENT.format(person=self.person),
            document.markdown[:30000],
        )
        document.kind = {"cv": "cv", "cover_letter": "cover_letter"}.get(info.kind, "document")
        document.title = info.title or document.title
        if document.kind == "cover_letter" and self.config.privacy.anonymize_letter_recipients:
            document.markdown = await self._text(
                "anonymize", prompts.ANONYMIZE_LETTER.format(person=self.person), document.markdown
            )
        return info.summary

    async def repo_card(self, document: SourceDocument) -> RepoCard:
        return await self._parse(
            "repo", RepoCard, prompts.REPO_CARD.format(person=self.person), document.markdown[:40000]
        )

    async def analyze(self, document: SourceDocument, section: Section) -> ChunkAnalysis:
        source = SOURCE_LABELS[document.kind] + f' "{document.title}"'
        instructions = prompts.ANALYZE_CHUNK.format(
            person=self.person, today=self.today, source=source, ontology=describe()
        )
        # document first, chunk last: the shared prefix hits the prompt cache across chunks
        text = f'<document>\n{document.markdown[:40000]}\n</document>\n\n<chunk path="{section.breadcrumb}">\n{section.text}\n</chunk>'
        return await self._parse("chunk", ChunkAnalysis, instructions, text)

    async def merge_duplicates(self, resolver: EntityResolver) -> None:
        """One call over the whole entity list; with less effort the model overlooks some names."""
        instructions = prompts.RESOLVE_ENTITIES.format(person=self.person)
        found = await self._parse("resolve", Duplicates, instructions, resolver.listing(), effort="high")
        resolver.merge(found.groups)

    # -- build ----------------------------------------------------------------------

    async def build(self) -> Bundle:
        assert self.llm is not None, "an LLM is required to build the bundle"
        documents = await self.collect()
        if not documents:
            raise RuntimeError("no sources found: add documents, a LinkedIn export or a GitHub username")

        summaries: dict[str, str | None] = {}
        cards: dict[str, RepoCard] = {}

        async def enrich(document: SourceDocument) -> None:
            if document.id.startswith("doc:"):
                summaries[document.id] = await self.classify(document)
            elif document.kind == "github":
                cards[document.id] = card = await self.repo_card(document)
                summaries[document.id] = card.summary
            else:
                summaries[document.id] = None

        await asyncio.gather(*(enrich(d) for d in documents))

        jobs: list[tuple[SourceDocument, Section]] = []
        for document in documents:
            sections = split_markdown(document.markdown)
            card = cards.get(document.id)
            if card:  # a compact overview chunk answers "what projects..." questions well
                overview = f"{card.summary}\n\n" + "\n".join(f"- {h}" for h in card.highlights)
                overview += "\n\nTechnologies: " + ", ".join(card.technologies)
                sections.insert(0, Section(f"{document.title} > Project overview", overview))
            jobs += [(document, section) for section in sections]
        log.info("analysing %d chunks", len(jobs))
        analyses = await asyncio.gather(*(self.analyze(d, s) for d, s in jobs))

        resolver = EntityResolver(self.person)
        chunks: list[Chunk] = []
        for n, ((document, section), analysis) in enumerate(zip(jobs, analyses, strict=True)):
            chunk = Chunk(
                id=f"c{n:04d}",
                source_id=document.id,
                breadcrumb=section.breadcrumb,
                text=section.text,
                context=analysis.context,
            )
            resolver.add(chunk.id, analysis.entities, analysis.relations)
            chunks.append(chunk)

        await self.merge_duplicates(resolver)
        graph = resolver.build()
        for chunk in chunks:
            chunk.entity_ids = graph.chunk_entities.get(chunk.id, [])
        chunk_vectors = await self._embed("chunks", [c.search_text for c in chunks])
        entity_vectors = await self._embed("entity-names", [e.name for e in graph.entities])
        log.info("graph: %d entities, %d relations", len(graph.entities), len(graph.relations))

        sources = [
            Source(
                id=d.id,
                kind=d.kind,
                title=d.title,
                url=d.url,
                updated_at=d.updated_at,
                summary=summaries.get(d.id),
            )
            for d in documents
        ]
        profile = await self.synthesize_profile(documents, cards)
        manifest = Manifest(
            built_at=datetime.now(UTC).isoformat(timespec="seconds"),
            person=self.person,
            subject_id=graph.subject_id,
            embedding_model=self.settings.azure_openai_embedding_deployment,
            dimensions=int(chunk_vectors.shape[1]),
            counts={
                "sources": len(sources),
                "chunks": len(chunks),
                "entities": len(graph.entities),
                "relations": len(graph.relations),
            },
        )
        return Bundle(
            manifest=manifest,
            profile=profile,
            sources=sources,
            chunks=chunks,
            entities=graph.entities,
            relations=graph.relations,
            chunk_vectors=chunk_vectors,
            entity_vectors=entity_vectors,
            cv_pdf=self._public_cv(),
        )

    async def _embed(self, namespace: str, texts: list[str]) -> np.ndarray:
        assert self.llm is not None
        model = (
            self.settings.azure_openai_embedding_deployment,
            self.settings.azure_openai_embedding_dimensions,
        )
        vectors: list[list[float] | None] = [
            self.cache.get(namespace, self.cache.key(model, t)) for t in texts
        ]
        missing = [i for i, v in enumerate(vectors) if v is None]
        if missing:
            fresh = await self.llm.embed([texts[i] for i in missing])
            for i, vector in zip(missing, fresh, strict=True):
                vectors[i] = vector.tolist()
                self.cache.put(namespace, self.cache.key(model, texts[i]), vectors[i])
        return np.asarray(vectors, dtype=np.float32)

    async def synthesize_profile(
        self, documents: list[SourceDocument], cards: dict[str, RepoCard]
    ) -> Profile:
        linkedin = [
            d.meta.get("records") for d in documents if d.kind == "linkedin" and d.meta.get("records")
        ]
        parts = []
        if linkedin:
            parts.append(
                f"<linkedin_records>\n{self.redact(json.dumps(linkedin, ensure_ascii=False))[:60000]}\n</linkedin_records>"
            )
        for document in documents:
            if document.kind in ("cv", "cover_letter") or (document.kind == "linkedin" and not document.meta):
                parts.append(
                    f'<document kind="{document.kind}" title="{document.title}">\n{document.markdown[:30000]}\n</document>'
                )
        projects = [
            f"- {d.title}: {cards[d.id].summary} ({', '.join(cards[d.id].technologies)})"
            for d in documents
            if d.id in cards
        ]
        if projects:
            parts.append("<github_projects>\n" + "\n".join(projects) + "\n</github_projects>")
        instructions = prompts.SYNTHESIZE_PROFILE.format(
            person=self.person, today=self.today, contacts=", ".join(self.config.privacy.shareable_contacts)
        )
        core = await self._parse("profile", ProfileCore, instructions, "\n\n".join(parts), effort="medium")
        core.contacts = [c for c in core.contacts if c.kind in self.config.privacy.shareable_contacts]

        repos = [d for d in documents if d.id in cards]
        repos.sort(key=lambda d: (cards[d.id].significance, d.meta.get("pushed_at") or ""), reverse=True)
        project_cards = [
            ProjectCard(
                name=d.title,
                url=d.url or "",
                summary=cards[d.id].summary,
                highlights=cards[d.id].highlights,
                technologies=cards[d.id].technologies,
                category=cards[d.id].category,
                language=d.meta.get("language"),
                stars=d.meta.get("stars", 0),
                commits=d.meta.get("commits"),
                updated_at=d.updated_at,
            )
            for d in repos
        ]
        return Profile(**core.model_dump(), projects=project_cards, years_of_experience=years_since(core))

    def _public_cv(self) -> bytes | None:
        name = self.config.documents.public_cv
        path = self.config.documents.path / name if name else None
        if path and path.exists():
            return path.read_bytes()
        if name:
            log.warning("public_cv %s not found", name)
        return None


def years_since(profile: ProfileCore) -> int | None:
    starts = [e.start for e in profile.experiences if e.start and re.match(r"^\d{4}", e.start)]
    if not starts:
        return None
    first = min(starts)
    today = date.today()
    months = (today.year - int(first[:4])) * 12 + today.month - (int(first[5:7]) if len(first) >= 7 else 1)
    return max(months // 12, 0)


async def run_ingestion(
    settings: Settings, config: SourcesConfig, llm: LLM | None, *, dry_run: bool = False, upload: bool = False
) -> Path:
    ingestor = Ingestor(settings, config, None if dry_run else llm)
    if dry_run:
        folder = ingestor.preview(await ingestor.collect())
        print(f"\nPreviews written to {folder}. Nothing was sent to the LLM.")
        return folder
    bundle = await ingestor.build()
    write_bundle(bundle, settings.knowledge_path)
    print(f"Bundle written to {settings.knowledge_path}: {bundle.manifest.counts}")
    if upload:
        if not settings.knowledge_blob_url:
            raise RuntimeError("KNOWLEDGE_BLOB_URL is not set: run `azd env get-values` after provisioning")
        from ..store import upload_bundle

        upload_bundle(settings.knowledge_path, settings.knowledge_blob_url)
        print(f"Uploaded to {settings.knowledge_blob_url}")
    return settings.knowledge_path
