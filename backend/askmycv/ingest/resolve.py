"""Entity resolution: turn per-chunk extractions into one deduplicated knowledge graph.

1. Exact pass: mentions with the same normalized name ("K8s" / "Kubernetes") merge; the
   entity takes the majority type across mentions.
2. LLM pass: the model reads the whole entity list and groups the names of one thing that no
   spelling rule catches (acronyms, translations, repository slugs, vendor prefixes). Names
   with contradicting version numbers never merge.
3. The profile subject is anchored: every mention of the person collapses into one node.
Relations are re-mapped to the merged entities and re-validated against the ontology.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field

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


class SameEntity(BaseModel):
    name: str
    ids: list[int]


class Duplicates(BaseModel):
    groups: list[SameEntity]


@dataclass
class _Group:
    names: Counter[str] = field(default_factory=Counter)
    types: Counter[str] = field(default_factory=Counter)
    descriptions: list[str] = field(default_factory=list)
    chunk_ids: list[str] = field(default_factory=list)
    preferred: str | None = None

    @property
    def name(self) -> str:
        return self.preferred or self.names.most_common(1)[0][0]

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
    subject_id: str | None


class EntityResolver:
    def __init__(self, subject: str) -> None:
        self.subject = subject
        self.subject_keys = {normalize_name(subject), normalize_name(subject.split()[0])}
        self._groups: dict[str, _Group] = defaultdict(_Group)
        self._merged_into: dict[str, str] = {}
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

    def listing(self) -> str:
        """The entities found so far, one per line: "id | type | name | description"."""
        rows = [
            (group.type, group.name, i, _merge_descriptions(group.descriptions, limit=200))
            for i, (key, group) in enumerate(self._groups.items())
            if key != "@subject"
        ]
        rows.sort(key=lambda row: (row[0], row[1].casefold()))
        return "\n".join(f"{i} | {type_} | {name} | {text}" for type_, name, i, text in rows)

    def merge(self, duplicates: list[SameEntity]) -> None:
        """Merge the groups of entities, by `listing` id, that are the same thing."""
        keys = list(self._groups)
        for duplicate in duplicates:
            found = {self._root(keys[i]) for i in duplicate.ids if 0 <= i < len(keys)} - {"@subject"}
            versions = [_versions(self._groups[key].names) for key in found]
            if len(found) < 2 or not all(v <= max(versions, key=len) for v in versions):
                continue
            keep, *others = sorted(found, key=lambda key: (-len(self._groups[key].chunk_ids), key))
            group = self._groups[keep]
            for key in others:
                group.absorb(self._groups.pop(key))
                self._merged_into[key] = keep
            if duplicate.name in group.names:
                group.preferred = duplicate.name

    def _root(self, key: str) -> str:
        while key in self._merged_into:
            key = self._merged_into[key]
        return key

    def build(self) -> ResolvedGraph:
        # stable ids: subject first, then by number of mentions
        ordered = sorted(
            self._groups.items(),
            key=lambda item: (item[0] != "@subject", -len(item[1].chunk_ids), item[1].name.lower()),
        )
        entity_of_key = {key: f"e{n:04d}" for n, (key, _) in enumerate(ordered)}
        entity_of_key |= {key: entity_of_key[self._root(key)] for key in self._merged_into}

        entities: list[Entity] = []
        for key, group in ordered:
            entities.append(
                Entity(
                    id=entity_of_key[key],
                    name=group.name,
                    type=group.type,
                    description=_merge_descriptions(group.descriptions),
                    aliases=[n for n, _ in group.names.most_common() if n != group.name],
                    chunk_ids=sorted(set(group.chunk_ids)),
                )
            )
        by_id = {e.id: e for e in entities}
        relations = self._map_relations(entity_of_key, by_id)
        chunk_entities = {
            chunk: sorted({entity_of_key[k] for k in chunk_keys})
            for chunk, chunk_keys in self._chunk_keys.items()
        }
        return ResolvedGraph(entities, relations, chunk_entities, entity_of_key.get("@subject"))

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


_NUMBER = re.compile(r"\d+(?:\.\d+)*")


def _versions(names: Iterable[str]) -> frozenset[str]:
    """Version numbers in the names; "2.0" counts as "2"."""
    return frozenset(n.removesuffix(".0") for name in names for n in _NUMBER.findall(name))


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
