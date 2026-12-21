"""Entity resolution: turn per-chunk extractions into one deduplicated knowledge graph.

1. Exact pass: mentions with the same normalized name ("K8s" / "Kubernetes") merge; the
   entity takes the majority type across mentions.
2. Semantic pass: entities of the same type whose name embeddings are very similar
   (cosine >= 0.92) merge, unless their names carry different version numbers.
3. The profile subject is anchored: every mention of the person collapses into one node.
Relations are re-mapped to the merged entities and re-validated against the ontology.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np
from pydantic import BaseModel

from ..knowledge import Entity, Relation
from ..ontology import EntityType, RelationType, is_allowed
from ..textutils import normalize_name


class ExtractedEntity(BaseModel):
    name: str
    type: EntityType
    description: str


class ExtractedRelation(BaseModel):
    source: str
    type: RelationType
    target: str
    description: str
    period: str | None


@dataclass
class _Group:
    names: Counter[str] = field(default_factory=Counter)
    types: Counter[str] = field(default_factory=Counter)
    descriptions: list[str] = field(default_factory=list)
    chunk_ids: list[str] = field(default_factory=list)

    @property
    def name(self) -> str:
        return self.names.most_common(1)[0][0]

    @property
    def type(self) -> str:
        return self.types.most_common(1)[0][0]

    def absorb(self, other: _Group) -> None:
        self.names.update(other.names)
        self.types.update(other.types)
        self.descriptions += other.descriptions
        self.chunk_ids += other.chunk_ids


@dataclass
class ResolvedGraph:
    entities: list[Entity]
    relations: list[Relation]
    chunk_entities: dict[str, list[str]]
    entity_vectors: np.ndarray
    subject_id: str | None


class EntityResolver:
    def __init__(self, subject: str, threshold: float = 0.92) -> None:
        self.subject = subject
        self.subject_keys = {normalize_name(subject), normalize_name(subject.split()[0])}
        self.threshold = threshold
        self._groups: dict[str, _Group] = defaultdict(_Group)
        self._relations: list[tuple[str, ExtractedRelation]] = []
        self._chunk_keys: dict[str, set[str]] = defaultdict(set)

    def _key(self, name: str, type_: str) -> str:
        key = normalize_name(name)
        return "@subject" if type_ == "Person" and key in self.subject_keys else key

    def add(self, chunk_id: str, entities: list[ExtractedEntity], relations: list[ExtractedRelation]) -> None:
        for entity in entities:
            if not entity.name.strip():
                continue
            key = self._key(entity.name, entity.type)
            group = self._groups[key]
            group.names[self.subject if key == "@subject" else entity.name.strip()] += 1
            group.types["Person" if key == "@subject" else entity.type] += 1
            if entity.description:
                group.descriptions.append(entity.description.strip())
            group.chunk_ids.append(chunk_id)
            self._chunk_keys[chunk_id].add(key)
        self._relations += [(chunk_id, r) for r in relations]

    def names(self) -> list[str]:
        """Names to embed for the semantic pass, aligned with the internal group order."""
        return [group.name for group in self._groups.values()]

    def build(self, name_vectors: np.ndarray | None) -> ResolvedGraph:
        keys = list(self._groups)
        parent = list(range(len(keys)))

        def find(i: int) -> int:
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        if name_vectors is not None and len(keys) > 1:
            by_type: dict[str, list[int]] = defaultdict(list)
            for i, key in enumerate(keys):
                if key != "@subject":
                    by_type[self._groups[key].type].append(i)
            for members in by_type.values():
                if len(members) < 2:
                    continue
                vectors = name_vectors[members]
                similarity = vectors @ vectors.T
                for a in range(len(members)):
                    for b in range(a + 1, len(members)):
                        i, j = members[a], members[b]
                        if similarity[a, b] >= self.threshold and _same_versions(
                            self._groups[keys[i]].name, self._groups[keys[j]].name
                        ):
                            ri, rj = find(i), find(j)
                            if ri != rj:
                                keep, drop = (
                                    (ri, rj)
                                    if len(self._groups[keys[ri]].chunk_ids)
                                    >= len(self._groups[keys[rj]].chunk_ids)
                                    else (rj, ri)
                                )
                                parent[drop] = keep

        merged: dict[int, _Group] = {}
        for i, key in enumerate(keys):
            root = find(i)
            if root not in merged:
                merged[root] = _Group()
            merged[root].absorb(self._groups[key])

        # stable ids: subject first, then by number of mentions
        ordered = sorted(
            merged, key=lambda r: (keys[r] != "@subject", -len(merged[r].chunk_ids), merged[r].name.lower())
        )
        entity_of_root = {root: f"e{n:04d}" for n, root in enumerate(ordered)}
        entity_of_key = {key: entity_of_root[find(i)] for i, key in enumerate(keys)}

        entities: list[Entity] = []
        for root in ordered:
            group = merged[root]
            names = [n for n, _ in group.names.most_common()]
            entities.append(
                Entity(
                    id=entity_of_root[root],
                    name=names[0],
                    type=group.type,
                    description=_merge_descriptions(group.descriptions),
                    aliases=names[1:6],
                    chunk_ids=sorted(set(group.chunk_ids)),
                )
            )
        by_id = {e.id: e for e in entities}
        relations = self._map_relations(entity_of_key, by_id)
        chunk_entities = {
            chunk: sorted({entity_of_key[k] for k in chunk_keys})
            for chunk, chunk_keys in self._chunk_keys.items()
        }
        dims = name_vectors.shape[1] if name_vectors is not None and len(name_vectors) else 0
        vectors = np.zeros((len(entities), dims), dtype=np.float32)
        if dims:
            for position, root in enumerate(ordered):
                vectors[position] = name_vectors[root]
        subject_id = entity_of_key.get("@subject")
        return ResolvedGraph(entities, relations, chunk_entities, vectors, subject_id)

    def _map_relations(self, entity_of_key: dict[str, str], by_id: dict[str, Entity]) -> list[Relation]:
        merged: dict[tuple[str, str, str], Relation] = {}
        for chunk_id, extracted in self._relations:
            source = self._lookup(extracted.source, entity_of_key)
            target = self._lookup(extracted.target, entity_of_key)
            if not source or not target or source == target:
                continue
            if not is_allowed(by_id[source].type, extracted.type, by_id[target].type):
                continue
            key = (source, extracted.type, target)
            relation = merged.get(key)
            if relation is None:
                merged[key] = Relation(
                    source=source,
                    target=target,
                    type=extracted.type,
                    description=extracted.description.strip(),
                    period=extracted.period,
                    chunk_ids=[chunk_id],
                )
            else:
                relation.period = relation.period or extracted.period
                if len(extracted.description) > len(relation.description):
                    relation.description = extracted.description.strip()
                if chunk_id not in relation.chunk_ids:
                    relation.chunk_ids.append(chunk_id)
        return _drop_contradicting_employment(list(merged.values()))

    def _lookup(self, name: str, entity_of_key: dict[str, str]) -> str | None:
        key = normalize_name(name)
        return entity_of_key.get("@subject" if key in self.subject_keys else key)


_DIGITS = re.compile(r"\d+")


def _same_versions(a: str, b: str) -> bool:
    return set(_DIGITS.findall(a)) == set(_DIGITS.findall(b))


def _merge_descriptions(descriptions: list[str], limit: int = 500) -> str:
    seen: set[str] = set()
    parts: list[str] = []
    for description in sorted(descriptions, key=len, reverse=True):
        key = description.casefold().rstrip(".")
        if key in seen or any(key in s for s in seen):
            continue
        seen.add(key)
        parts.append(description if description.endswith(".") else description + ".")
    text = " ".join(parts)
    return text if len(text) <= limit else text[: limit - 1].rsplit(" ", 1)[0] + "…"


_ONGOING = re.compile(r"present|ongoing|current|today|oggi|in corso|attuale", re.I)


def _drop_contradicting_employment(relations: list[Relation]) -> list[Relation]:
    """The same person-organization pair cannot be both WORKS_AT and WORKED_AT."""
    pairs: dict[tuple[str, str], dict[str, Relation]] = defaultdict(dict)
    for relation in relations:
        if relation.type in ("WORKS_AT", "WORKED_AT"):
            pairs[(relation.source, relation.target)][relation.type] = relation
    dropped: set[int] = set()
    for found in pairs.values():
        if len(found) == 2:
            current, past = found["WORKS_AT"], found["WORKED_AT"]
            ongoing = any(_ONGOING.search(r.period or "") for r in (current, past))
            dropped.add(id(past if ongoing else current))
    return [r for r in relations if id(r) not in dropped]
