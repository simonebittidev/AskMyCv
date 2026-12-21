"""Strict knowledge-graph ontology shared by every source (CV, LinkedIn, GitHub, documents).

Extraction uses structured outputs constrained to these enums, and relations outside
PATTERNS are dropped: the model cannot invent node or edge types.
"""

from __future__ import annotations

from typing import Literal, get_args

EntityType = Literal[
    "Person",
    "Organization",
    "Role",
    "Project",
    "PersonalProject",
    "ProgrammingLanguage",
    "Framework",
    "Database",
    "CloudService",
    "DevOpsTool",
    "Technology",
    "Concept",
    "Methodology",
    "Domain",
    "Skill",
    "Language",
    "Degree",
    "Certification",
    "Course",
    "Award",
    "Location",
    "Motivation",
    "Activity",
]

RelationType = Literal[
    "WORKS_AT",
    "WORKED_AT",
    "HELD_ROLE",
    "ROLE_AT",
    "WORKED_ON",
    "BUILT",
    "DELIVERED_FOR",
    "USES",
    "IMPLEMENTS",
    "APPLIES",
    "IN_DOMAIN",
    "SKILLED_IN",
    "SPEAKS",
    "STUDIED_AT",
    "EARNED",
    "ISSUED_BY",
    "LOCATED_IN",
    "MOTIVATED_BY",
    "PARTICIPATED_IN",
    "RELATED_TO",
]

ENTITY_TYPES: dict[str, str] = {
    "Person": "the profile subject, or a person who recommended them",
    "Organization": "company, client, university, school, community or certification body",
    "Role": "job title or position (e.g. Senior Software Engineer)",
    "Project": "work or client project",
    "PersonalProject": "personal, side or open-source project, including GitHub repositories",
    "ProgrammingLanguage": "programming or query language (Python, C#, TypeScript, Cypher, SQL)",
    "Framework": "framework, library or SDK (FastAPI, LangGraph, React, Bot Framework, .NET)",
    "Database": "database or data store (PostgreSQL, Neo4j, Cosmos DB, Redis)",
    "CloudService": "cloud platform or managed service (Azure, Azure Functions, Azure OpenAI, AWS Lambda)",
    "DevOpsTool": "CI/CD, containers, IaC, monitoring or collaboration tool (Docker, Kubernetes, Bicep, Azure DevOps)",
    "Technology": "other technology, protocol, API, AI model or platform (REST, OAuth 2.0, GPT, Asterisk)",
    "Concept": "architecture, pattern or technique (RAG, knowledge graph, microservices, dependency injection)",
    "Methodology": "way of working (Agile, Scrum, TDD, code review, clean code)",
    "Domain": "business or technical domain (telecommunications, healthcare, conversational AI)",
    "Skill": "soft or professional skill (problem solving, mentoring, design thinking)",
    "Language": "natural language spoken (Italian, English)",
    "Degree": "diploma or academic degree",
    "Certification": "professional certification",
    "Course": "training course",
    "Award": "honor, prize or award",
    "Location": "city, region or country",
    "Motivation": "value, interest, aspiration or career goal (often from cover letters)",
    "Activity": "volunteering, community, talk, sport or other activity",
}

RELATION_TYPES: dict[str, str] = {
    "WORKS_AT": "current employment (ongoing today)",
    "WORKED_AT": "past employment (ended before today)",
    "HELD_ROLE": "person held or holds a role",
    "ROLE_AT": "role was or is held at an organization",
    "WORKED_ON": "person worked on a work project",
    "BUILT": "person created a personal project",
    "DELIVERED_FOR": "project delivered for or within an organization",
    "USES": "role or project uses a technology",
    "IMPLEMENTS": "project implements a concept or pattern",
    "APPLIES": "applies a methodology",
    "IN_DOMAIN": "belongs to a domain",
    "SKILLED_IN": "person has a skill or knows a technology",
    "SPEAKS": "person speaks a language (put the level in the description)",
    "STUDIED_AT": "person studied at an organization",
    "EARNED": "person earned a degree, certification, course or award",
    "ISSUED_BY": "credential issued by an organization",
    "LOCATED_IN": "located in a place",
    "MOTIVATED_BY": "person is driven by a motivation",
    "PARTICIPATED_IN": "person took part in an activity",
    "RELATED_TO": "two technologies or concepts are closely related",
}

TECH = ("ProgrammingLanguage", "Framework", "Database", "CloudService", "DevOpsTool", "Technology")
_WORK = ("Role", "Project", "PersonalProject")
_CREDENTIALS = ("Degree", "Certification", "Course", "Award")

_RULES: list[tuple[tuple[str, ...], str, tuple[str, ...]]] = [
    (("Person",), "WORKS_AT", ("Organization",)),
    (("Person",), "WORKED_AT", ("Organization",)),
    (("Person",), "HELD_ROLE", ("Role",)),
    (("Role",), "ROLE_AT", ("Organization",)),
    (("Person",), "WORKED_ON", ("Project",)),
    (("Person",), "BUILT", ("PersonalProject",)),
    (("Project",), "DELIVERED_FOR", ("Organization",)),
    (_WORK, "USES", TECH),
    (_WORK, "IMPLEMENTS", ("Concept",)),
    (("Person", *_WORK), "APPLIES", ("Methodology",)),
    (("Person", "Organization", *_WORK), "IN_DOMAIN", ("Domain",)),
    (("Person",), "SKILLED_IN", (*TECH, "Concept", "Skill", "Methodology", "Domain")),
    (("Person",), "SPEAKS", ("Language",)),
    (("Person",), "STUDIED_AT", ("Organization",)),
    (("Person",), "EARNED", _CREDENTIALS),
    (_CREDENTIALS, "ISSUED_BY", ("Organization",)),
    (("Person", "Organization"), "LOCATED_IN", ("Location",)),
    (("Person",), "MOTIVATED_BY", ("Motivation",)),
    (("Person",), "PARTICIPATED_IN", ("Activity",)),
    ((*TECH, "Concept"), "RELATED_TO", (*TECH, "Concept")),
]

PATTERNS: frozenset[tuple[str, str, str]] = frozenset(
    (source, relation, target)
    for sources, relation, targets in _RULES
    for source in sources
    for target in targets
)

assert set(ENTITY_TYPES) == set(get_args(EntityType))
assert set(RELATION_TYPES) == set(get_args(RelationType))
assert {relation for _, relation, _ in _RULES} == set(get_args(RelationType))


def is_allowed(source_type: str, relation: str, target_type: str) -> bool:
    return (source_type, relation, target_type) in PATTERNS


def describe() -> str:
    """Ontology rendered for extraction prompts."""
    types = "\n".join(f"- {name}: {desc}" for name, desc in ENTITY_TYPES.items())
    rules = "\n".join(
        f"- {' | '.join(sources)} -[{relation}]-> {' | '.join(targets)}: {RELATION_TYPES[relation]}"
        for sources, relation, targets in _RULES
    )
    return f"Entity types:\n{types}\n\nAllowed relations:\n{rules}"
