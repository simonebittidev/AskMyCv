from __future__ import annotations

import hashlib
from collections.abc import AsyncIterator
from typing import Any

import numpy as np
import pytest

from askmycv.chat import Plan, RankedPassage, Ranking
from askmycv.knowledge import (
    Bundle,
    Chunk,
    Contact,
    Entity,
    Experience,
    KnowledgeBase,
    Manifest,
    Profile,
    Relation,
    SkillGroup,
    Source,
)
from askmycv.textutils import tokenize

DIMS = 64


def fake_vectors(texts: list[str]) -> np.ndarray:
    """Hashed bag-of-words: texts sharing words get similar vectors."""
    out = np.zeros((len(texts), DIMS), dtype=np.float32)
    for row, text in enumerate(texts):
        for token in tokenize(text):
            out[row, int(hashlib.md5(token.encode()).hexdigest(), 16) % DIMS] += 1
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    return out / np.clip(norms, 1e-9, None)


class FakeLLM:
    def __init__(self, plan: Plan | None = None, answer: str = "Simone works at Vodafone [1].") -> None:
        self.plan = plan or Plan(
            standalone_question="Where does Simone work?",
            language="en",
            intent="profile",
            search_queries=["Simone current employer Vodafone"],
            entities=["Vodafone"],
            follow_ups=["Which technologies does he use?"],
        )
        self.answer = answer
        self.instructions: list[str] = []

    async def parse(self, *, instructions: str, input: Any, schema: type, effort: str | None = None) -> Any:
        self.instructions.append(instructions)
        if schema is Plan:
            return self.plan
        if schema is Ranking:
            return Ranking(passages=[RankedPassage(id=str(i), score=max(3 - i, 0)) for i in range(6)])
        raise AssertionError(f"unexpected schema {schema}")

    async def text(self, *, instructions: str, input: Any, effort: str | None = None) -> str:
        return "text"

    async def stream(self, *, instructions: str, input: Any) -> AsyncIterator[str]:
        self.instructions.append(instructions)
        for word in self.answer.split(" "):
            yield word + " "

    async def embed(self, texts: list[str], dimensions: int | None = None) -> np.ndarray:
        return fake_vectors(texts)


def make_bundle() -> Bundle:
    sources = [
        Source(id="doc:cv.pdf", kind="cv", title="CV 2026"),
        Source(id="github:me/AskMyCv", kind="github", title="AskMyCv", url="https://github.com/me/AskMyCv"),
    ]
    chunks = [
        Chunk(
            id="c0000",
            source_id="doc:cv.pdf",
            breadcrumb="Experience > Vodafone",
            context="From the CV: current role at Vodafone.",
            text="Senior Software Engineer at Vodafone since November 2021. Builds AI chatbots with LangGraph on Azure.",
            entity_ids=["e0000", "e0001", "e0002", "e0003"],
        ),
        Chunk(
            id="c0001",
            source_id="doc:cv.pdf",
            breadcrumb="Experience > Progel",
            context="From the CV: past role at Progel.",
            text="Full Stack Developer at Progel from 2015 to 2019 with .NET Core and Xamarin.",
            entity_ids=["e0000", "e0004", "e0005"],
        ),
        Chunk(
            id="c0002",
            source_id="github:me/AskMyCv",
            breadcrumb="AskMyCv > Project overview",
            context="GitHub project AskMyCv: GraphRAG chatbot about the CV.",
            text="AskMyCv is a GraphRAG assistant deployed on Azure Container Apps with Bicep and LangGraph.",
            entity_ids=["e0000", "e0002", "e0003", "e0006"],
        ),
    ]
    entities = [
        Entity(id="e0000", name="Simone Bitti", type="Person", chunk_ids=["c0000", "c0001", "c0002"]),
        Entity(
            id="e0001",
            name="Vodafone",
            type="Organization",
            description="Telecom company.",
            chunk_ids=["c0000"],
        ),
        Entity(
            id="e0002",
            name="LangGraph",
            type="Framework",
            description="Agent framework.",
            chunk_ids=["c0000", "c0002"],
        ),
        Entity(
            id="e0003",
            name="Azure",
            type="CloudService",
            description="Microsoft cloud.",
            chunk_ids=["c0000", "c0002"],
        ),
        Entity(id="e0004", name="Progel", type="Organization", chunk_ids=["c0001"]),
        Entity(id="e0005", name=".NET", type="Framework", aliases=["dotnet"], chunk_ids=["c0001"]),
        Entity(id="e0006", name="AskMyCv", type="PersonalProject", chunk_ids=["c0002"]),
    ]
    relations = [
        Relation(
            source="e0000", target="e0001", type="WORKS_AT", period="2021-11 – present", chunk_ids=["c0000"]
        ),
        Relation(
            source="e0000", target="e0004", type="WORKED_AT", period="2015-09 – 2019-09", chunk_ids=["c0001"]
        ),
        Relation(source="e0000", target="e0006", type="BUILT", chunk_ids=["c0002"]),
        Relation(source="e0006", target="e0002", type="USES", chunk_ids=["c0002"]),
        Relation(source="e0006", target="e0003", type="USES", chunk_ids=["c0002"]),
    ]
    profile = Profile(
        name="Simone Bitti",
        headline="Senior Software Engineer, AI and conversational systems",
        location="Italy",
        summary="Builds AI assistants on Azure.",
        experiences=[
            Experience(
                organization="Vodafone",
                role="Senior Software Engineer",
                start="2021-11",
                summary="AI chatbots.",
            ),
            Experience(
                organization="Progel",
                role="Full Stack Developer",
                start="2015-09",
                end="2019-09",
                summary="Web apps.",
            ),
        ],
        education=[],
        credentials=[],
        languages=[],
        skill_groups=[SkillGroup(category="AI & LLM", items=["LangGraph", "RAG"])],
        motivations=[],
        contacts=[Contact(kind="github", label="GitHub", url="https://github.com/me")],
        years_of_experience=11,
    )
    manifest = Manifest(
        built_at="2026-12-20T10:00:00+00:00",
        person="Simone Bitti",
        subject_id="e0000",
        embedding_model="fake",
        dimensions=DIMS,
    )
    return Bundle(
        manifest=manifest,
        profile=profile,
        sources=sources,
        chunks=chunks,
        entities=entities,
        relations=relations,
        chunk_vectors=fake_vectors([c.search_text for c in chunks]),
        entity_vectors=fake_vectors([e.name for e in entities]),
        cv_pdf=b"%PDF-1.7 fake",
    )


@pytest.fixture
def bundle() -> Bundle:
    return make_bundle()


@pytest.fixture
def kb(bundle: Bundle) -> KnowledgeBase:
    return KnowledgeBase(bundle)
