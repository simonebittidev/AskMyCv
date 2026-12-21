"""Knowledge bundle: data model, (de)serialization and the in-memory GraphRAG index.

The ingestion pipeline compiles every source into one versioned `bundle.zip`
(profile, chunks, knowledge graph, embeddings). The API loads it in memory and serves
hybrid retrieval (dense + BM25 + entity lookup, fused with RRF) plus graph expansion.
"""

from __future__ import annotations

import io
import json
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field

from .config import ContactKind
from .textutils import BM25, normalize_name, rrf, tokenize

SourceKind = Literal["cv", "linkedin", "github", "cover_letter", "document"]
SCHEMA_VERSION = 1

# ---------------------------------------------------------------------------
# Profile (structured view of the person, synthesized at ingestion)
# Fields without scalar defaults so the same models work as LLM structured outputs.
# ---------------------------------------------------------------------------


class Experience(BaseModel):
    organization: str
    role: str
    start: str | None = Field(None, description="YYYY-MM")
    end: str | None = Field(None, description="YYYY-MM, null when ongoing")
    location: str | None = None
    summary: str
    highlights: list[str] = Field(default_factory=list)
    technologies: list[str] = Field(default_factory=list)


class Education(BaseModel):
    institution: str
    degree: str
    start: str | None = None
    end: str | None = None
    details: str | None = None


class Credential(BaseModel):
    name: str
    kind: Literal["certification", "course", "award"]
    issuer: str | None = None
    date: str | None = Field(None, description="YYYY-MM")


class SpokenLanguage(BaseModel):
    name: str
    level: str


class SkillGroup(BaseModel):
    category: str
    items: list[str]


class Contact(BaseModel):
    kind: ContactKind
    label: str
    url: str


class ProfileCore(BaseModel):
    name: str
    headline: str
    location: str | None = None
    summary: str
    experiences: list[Experience]
    education: list[Education]
    credentials: list[Credential]
    languages: list[SpokenLanguage]
    skill_groups: list[SkillGroup]
    motivations: list[str]
    contacts: list[Contact]


class ProjectCard(BaseModel):
    name: str
    url: str
    summary: str
    highlights: list[str] = Field(default_factory=list)
    technologies: list[str] = Field(default_factory=list)
    category: str = "other"
    language: str | None = None
    stars: int = 0
    commits: int | None = None
    updated_at: str | None = None


class Profile(ProfileCore):
    projects: list[ProjectCard] = Field(default_factory=list)
    years_of_experience: int | None = None


# ---------------------------------------------------------------------------
# Lexical graph + knowledge graph
# ---------------------------------------------------------------------------


class Source(BaseModel):
    id: str
    kind: SourceKind
    title: str
    url: str | None = None
    updated_at: str | None = None
    summary: str | None = None


class Chunk(BaseModel):
    id: str
    source_id: str
    breadcrumb: str
    text: str
    context: str = ""
    entity_ids: list[str] = Field(default_factory=list)

    @property
    def search_text(self) -> str:
        return f"{self.context}\n\n{self.breadcrumb}\n{self.text}"


class Entity(BaseModel):
    id: str
    name: str
    type: str
    description: str = ""
    aliases: list[str] = Field(default_factory=list)
    chunk_ids: list[str] = Field(default_factory=list)


class Relation(BaseModel):
    source: str
    target: str
    type: str
    description: str = ""
    period: str | None = None
    chunk_ids: list[str] = Field(default_factory=list)


class Manifest(BaseModel):
    schema_version: int = SCHEMA_VERSION
    built_at: str
    person: str
    subject_id: str | None
    embedding_model: str
    dimensions: int
    counts: dict[str, int] = Field(default_factory=dict)


@dataclass
class Bundle:
    manifest: Manifest
    profile: Profile
    sources: list[Source]
    chunks: list[Chunk]
    entities: list[Entity]
    relations: list[Relation]
    chunk_vectors: np.ndarray
    entity_vectors: np.ndarray
    cv_pdf: bytes | None = None


def write_bundle(bundle: Bundle, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    vectors = io.BytesIO()
    np.savez_compressed(
        vectors,
        chunks=bundle.chunk_vectors.astype(np.float16),
        entities=bundle.entity_vectors.astype(np.float16),
    )
    tmp = path.with_suffix(".tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("manifest.json", bundle.manifest.model_dump_json(indent=2))
        zf.writestr("profile.json", bundle.profile.model_dump_json(indent=2))
        zf.writestr("sources.json", _dump(bundle.sources))
        zf.writestr("chunks.json", _dump(bundle.chunks))
        zf.writestr(
            "graph.json",
            json.dumps({"entities": _plain(bundle.entities), "relations": _plain(bundle.relations)}),
        )
        zf.writestr("vectors.npz", vectors.getvalue())
        if bundle.cv_pdf:
            zf.writestr("cv.pdf", bundle.cv_pdf)
    tmp.replace(path)


def read_bundle(data: bytes) -> Bundle:
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        manifest = Manifest.model_validate_json(zf.read("manifest.json"))
        if manifest.schema_version != SCHEMA_VERSION:
            raise ValueError(f"unsupported bundle schema {manifest.schema_version}")
        graph = json.loads(zf.read("graph.json"))
        vectors = np.load(io.BytesIO(zf.read("vectors.npz")), allow_pickle=False)
        return Bundle(
            manifest=manifest,
            profile=Profile.model_validate_json(zf.read("profile.json")),
            sources=[Source.model_validate(s) for s in json.loads(zf.read("sources.json"))],
            chunks=[Chunk.model_validate(c) for c in json.loads(zf.read("chunks.json"))],
            entities=[Entity.model_validate(e) for e in graph["entities"]],
            relations=[Relation.model_validate(r) for r in graph["relations"]],
            chunk_vectors=vectors["chunks"].astype(np.float32),
            entity_vectors=vectors["entities"].astype(np.float32),
            cv_pdf=zf.read("cv.pdf") if "cv.pdf" in zf.namelist() else None,
        )


def _plain(items: list[BaseModel]) -> list[dict[str, Any]]:
    return [item.model_dump(exclude_defaults=True) for item in items]


def _dump(items: list[BaseModel]) -> str:
    return json.dumps(_plain(items), ensure_ascii=False)


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------


@dataclass
class Passage:
    chunk: Chunk
    source: Source
    score: float


@dataclass
class GraphContext:
    facts: list[str]
    entities: list[Entity]
    related: list[Passage]


class KnowledgeBase:
    """In-memory GraphRAG index over one bundle."""

    def __init__(self, bundle: Bundle) -> None:
        self.bundle = bundle
        self.manifest = bundle.manifest
        self.profile = bundle.profile
        self.chunks = bundle.chunks
        self.entities = bundle.entities
        self.relations = bundle.relations
        self.sources = {s.id: s for s in bundle.sources}
        self.entity_by_id = {e.id: e for e in self.entities}
        self.subject_id = bundle.manifest.subject_id
        self._chunk_pos = {c.id: i for i, c in enumerate(self.chunks)}
        self._chunk_vectors = bundle.chunk_vectors
        self._entity_vectors = bundle.entity_vectors
        self._bm25 = BM25([tokenize(c.search_text) for c in self.chunks])
        self._names: dict[str, int] = {}
        for pos, entity in enumerate(self.entities):
            for name in (entity.name, *entity.aliases):
                self._names.setdefault(normalize_name(name), pos)
        self._entity_chunks: dict[str, list[int]] = {
            e.id: [self._chunk_pos[c] for c in e.chunk_ids if c in self._chunk_pos] for e in self.entities
        }
        self._relations_of: dict[str, list[Relation]] = defaultdict(list)
        for relation in self.relations:
            self._relations_of[relation.source].append(relation)
            self._relations_of[relation.target].append(relation)

    # -- search ---------------------------------------------------------------

    def search(
        self,
        queries: list[str],
        query_vectors: np.ndarray | None,
        hints: list[str] | None = None,
        hint_vectors: np.ndarray | None = None,
        limit: int = 24,
    ) -> list[Passage]:
        """Hybrid search: dense + BM25 for every query, plus chunks of the entities the
        question is about, fused with reciprocal rank fusion. Without vectors: BM25 only."""
        if not self.chunks:
            return []
        rankings: list[list[int]] = []
        for i, query in enumerate(queries):
            if query_vectors is not None:
                dense = self._chunk_vectors @ query_vectors[i]
                rankings.append([int(j) for j in np.argsort(-dense)[:40]])
            rankings.append(self._bm25.top(tokenize(query), 40))
        matched = self.match_entities(hints or [], hint_vectors)
        if matched:
            mentions = Counter(pos for entity in matched for pos in self._entity_chunks[entity.id])
            rankings.append([pos for pos, _ in mentions.most_common(30)])
        return [self._passage(pos, score) for pos, score in rrf([r for r in rankings if r])[:limit]]

    def match_entities(
        self, names: list[str], vectors: np.ndarray | None = None, threshold: float = 0.82
    ) -> list[Entity]:
        found: list[Entity] = []
        for i, name in enumerate(names):
            pos = self._names.get(normalize_name(name))
            if pos is None and vectors is not None and len(self.entities):
                similarities = self._entity_vectors @ vectors[i]
                best = int(np.argmax(similarities))
                pos = best if similarities[best] >= threshold else None
            if pos is not None:
                entity = self.entities[pos]
                if entity.id != self.subject_id and entity not in found:
                    found.append(entity)
        return found

    def passage(self, chunk_id: str) -> Passage | None:
        pos = self._chunk_pos.get(chunk_id)
        return None if pos is None else self._passage(pos, 0.0)

    def _passage(self, pos: int, score: float) -> Passage:
        chunk = self.chunks[pos]
        return Passage(chunk, self.sources[chunk.source_id], float(score))

    # -- graph ----------------------------------------------------------------

    def expand(self, passages: list[Passage], max_facts: int = 40, max_related: int = 4) -> GraphContext:
        """Walk the graph from the selected chunks: their entities, the relations among
        them and other chunks that share those entities."""
        seeds = {p.chunk.id for p in passages}
        weight = Counter(e for p in passages for e in p.chunk.entity_ids if e != self.subject_id)
        focus = {e for e, _ in weight.most_common(14)}
        known = set(weight) | ({self.subject_id} if self.subject_id else set())

        scored: list[tuple[int, Relation]] = []
        seen: set[tuple[str, str, str]] = set()
        for entity_id in focus:
            for relation in self._relations_of[entity_id]:
                key = (relation.source, relation.type, relation.target)
                if key in seen or relation.source not in known or relation.target not in known:
                    continue
                seen.add(key)
                scored.append((weight[relation.source] + weight[relation.target], relation))
        scored.sort(key=lambda item: item[0], reverse=True)
        facts = [self.describe_relation(r) for _, r in scored[:max_facts]]

        overlap: Counter[int] = Counter()
        for entity_id, w in weight.items():
            for pos in self._entity_chunks.get(entity_id, []):
                if self.chunks[pos].id not in seeds:
                    overlap[pos] += w
        related = [self._passage(pos, s) for pos, s in overlap.most_common(max_related) if s >= 2]
        entities = [self.entity_by_id[e] for e, _ in weight.most_common(12)]
        return GraphContext(facts=facts, entities=entities, related=related)

    def describe_relation(self, relation: Relation) -> str:
        source, target = self.entity_by_id[relation.source], self.entity_by_id[relation.target]
        text = f"{source.name} -[{relation.type}]-> {target.name}"
        if relation.period:
            text += f" ({relation.period})"
        if relation.description:
            text += f": {relation.description}"
        return text

    def graph(self) -> dict[str, Any]:
        """Nodes and links for the graph explorer."""
        degree: Counter[str] = Counter()
        for relation in self.relations:
            degree[relation.source] += 1
            degree[relation.target] += 1
        nodes = []
        for entity in self.entities:
            kinds = sorted(
                {self.sources[self.chunks[p].source_id].kind for p in self._entity_chunks[entity.id]}
            )
            nodes.append(
                {
                    "id": entity.id,
                    "name": entity.name,
                    "type": entity.type,
                    "description": entity.description,
                    "degree": degree[entity.id],
                    "sources": kinds,
                    "subject": entity.id == self.subject_id,
                }
            )
        links = [
            {
                "source": r.source,
                "target": r.target,
                "type": r.type,
                "period": r.period,
                "description": r.description,
            }
            for r in self.relations
        ]
        return {"nodes": nodes, "links": links}

    def stats(self) -> dict[str, Any]:
        by_kind = Counter(s.kind for s in self.sources.values())
        return {
            "built_at": self.manifest.built_at,
            "sources": dict(by_kind),
            "chunks": len(self.chunks),
            "entities": len(self.entities),
            "relations": len(self.relations),
            "cv_available": self.bundle.cv_pdf is not None,
        }
