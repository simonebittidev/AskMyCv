from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from askmycv.config import DocumentsSource, LinkedInSource, Settings, SourcesConfig
from askmycv.ingest.pipeline import ChunkAnalysis, DocumentInfo, Ingestor
from askmycv.ingest.resolve import Duplicates, ExtractedEntity, ExtractedRelation, SameEntity
from askmycv.knowledge import ProfileCore

from .conftest import FakeLLM, fake_vectors


class IngestLLM(FakeLLM):
    """Reads "Built <project>." in a chunk and recognizes the two spellings of one project."""

    def __init__(self) -> None:
        super().__init__()
        self.calls: list[str] = []

    async def parse(self, *, instructions: str, input: Any, schema: type, effort: str | None = None) -> Any:
        self.calls.append(schema.__name__)
        if schema is DocumentInfo:
            return DocumentInfo(kind="cv", title="CV", language="en", date=None, summary="A CV.")
        if schema is ChunkAnalysis:
            project = input.split("Built ")[-1].split(".")[0]
            return ChunkAnalysis(
                context=f"About {project}.",
                entities=[
                    ExtractedEntity(name="Simone Bitti", type="Person", description=""),
                    ExtractedEntity(name=project, type="PersonalProject", description="A chatbot."),
                ],
                relations=[
                    ExtractedRelation(
                        source="Simone Bitti", type="BUILT", target=project, description="", period=None
                    )
                ],
            )
        if schema is Duplicates:
            rows = [line.split(" | ") for line in input.splitlines()]
            same = [int(i) for i, _, name, _ in rows if name.replace(" ", "").lower() == "askmycv"]
            return Duplicates(groups=[SameEntity(name="Ask My CV", ids=same)])
        assert schema is ProfileCore
        return ProfileCore(
            name="Simone Bitti",
            headline="Engineer",
            summary="",
            experiences=[],
            education=[],
            credentials=[],
            languages=[],
            skill_groups=[],
            motivations=[],
            contacts=[],
        )


async def test_build_merges_one_project_named_differently_by_two_sources(tmp_path: Path) -> None:
    documents = tmp_path / "documents"
    documents.mkdir()
    (documents / "cv.md").write_text("# CV\n\nBuilt AskMyCv.")
    (documents / "portfolio.md").write_text("# Portfolio\n\nBuilt Ask My CV.")
    settings = Settings(_env_file=None, cache_dir=tmp_path / "cache", linkedin_access_token="")
    config = SourcesConfig(
        person="Simone Bitti",
        documents=DocumentsSource(path=documents),
        linkedin=LinkedInSource(path=tmp_path / "linkedin"),
    )
    llm = IngestLLM()
    bundle = await Ingestor(settings, config, llm).build()

    assert [(e.name, e.aliases) for e in bundle.entities] == [
        ("Simone Bitti", []),
        ("Ask My CV", ["AskMyCv"]),
    ]
    assert [(r.type, r.target) for r in bundle.relations] == [("BUILT", "e0001")]
    assert [c.entity_ids for c in bundle.chunks] == [["e0000", "e0001"]] * 2
    assert np.allclose(bundle.entity_vectors, fake_vectors(["Simone Bitti", "Ask My CV"]))

    calls = len(llm.calls)
    await Ingestor(settings, config, llm).build()
    assert len(llm.calls) == calls  # every answer comes from the cache
