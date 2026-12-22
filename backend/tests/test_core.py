from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from askmycv import config
from askmycv.ingest.resolve import EntityResolver, ExtractedEntity, ExtractedRelation, SameEntity
from askmycv.knowledge import KnowledgeBase, read_bundle, write_bundle
from askmycv.ontology import is_allowed
from askmycv.store import KnowledgeStore
from askmycv.textutils import BM25, normalize_name, redact_phone_numbers, rrf, split_markdown, tokenize

from .conftest import fake_vectors


def test_tokenize_keeps_tech_terms_and_parts() -> None:
    tokens = tokenize("Esperienza con C#, Node.js e Azure-DevOps per l'attività")
    assert {"c#", "node.js", "node", "js", "azure-devops", "azure", "devops", "attivita"} <= set(tokens)
    assert "con" not in tokens


def test_bm25_and_rrf_rank_relevant_documents_first() -> None:
    docs = [tokenize(t) for t in ["kubernetes docker helm", "python fastapi", "docker compose python"]]
    bm25 = BM25(docs)
    assert bm25.top(tokenize("docker kubernetes"), 3)[0] == 0
    assert bm25.top(tokenize("unknown"), 3) == []
    fused = rrf([[0, 1, 2], [2, 0]])
    assert [item for item, _ in fused][:2] == [0, 2]


def test_split_markdown_tracks_headings_merges_small_and_splits_long() -> None:
    long_paragraphs = "\n\n".join(f"Paragraph {i} " + "word " * 60 for i in range(12))
    markdown = f"# CV\n## Skills\nPython\n### Cloud\nAzure\n## Experience\n### Vodafone\n{long_paragraphs}\n## Languages\nItalian C2"
    sections = split_markdown(markdown, max_chars=1000)
    crumbs = [s.breadcrumb for s in sections]
    assert crumbs[0] == "CV > Skills"  # "Cloud" merged into its small sibling section
    assert "Azure" in sections[0].text
    assert sum(c == "CV > Experience > Vodafone" for c in crumbs) > 1
    assert all(len(s.text) <= 1000 for s in sections)
    assert crumbs[-1] == "CV > Languages"


def test_redaction_removes_phones_but_not_dates() -> None:
    text = "Call +39 300 123 4567 or 300-1234567. Worked 2015 - 2019, Nov 2021, 3072 dims."
    redacted = redact_phone_numbers(text)
    assert "123 4567" not in redacted and "1234567" not in redacted
    assert "2015 - 2019" in redacted and "3072" in redacted


def test_normalize_name_aliases() -> None:
    assert normalize_name("K8s") == normalize_name("Kubernetes") or normalize_name("K8s") == "kubernetes"
    assert normalize_name(".NET") == normalize_name("dotnet") == ".net"
    assert normalize_name("Azure-DevOps") == "azure devops"
    assert normalize_name("HTML5") == normalize_name("html")


def test_ontology_rejects_invalid_patterns() -> None:
    assert is_allowed("Person", "WORKS_AT", "Organization")
    assert not is_allowed("Organization", "WORKS_AT", "Person")
    assert is_allowed("PersonalProject", "USES", "CloudService")


def listing_ids(resolver: EntityResolver) -> dict[str, int]:
    rows = [line.split(" | ") for line in resolver.listing().splitlines()]
    return {name: int(i) for i, _, name, _ in rows}


def test_resolver_merges_mentions_anchors_subject_and_validates_relations() -> None:
    resolver = EntityResolver("Simone Bitti")
    resolver.add(
        "c1",
        [
            ExtractedEntity(name="Simone", type="Person", description="The engineer."),
            ExtractedEntity(name="K8s", type="DevOpsTool", description="Orchestrator."),
            ExtractedEntity(name="Vodafone", type="Organization", description="Telco."),
        ],
        [
            ExtractedRelation(
                source="Simone",
                type="WORKS_AT",
                target="Vodafone",
                description="",
                period="2021-11 – present",
            ),
            ExtractedRelation(
                source="Vodafone", type="WORKS_AT", target="Simone", description="", period=None
            ),
        ],
    )
    resolver.add(
        "c2",
        [
            ExtractedEntity(name="Simone Bitti", type="Person", description="Senior engineer."),
            ExtractedEntity(name="Kubernetes", type="DevOpsTool", description="Container orchestration."),
            ExtractedEntity(name="Vodafone Italia", type="Organization", description="Telco."),
        ],
        [
            ExtractedRelation(
                source="Simone Bitti",
                type="WORKED_AT",
                target="Vodafone",
                description="",
                period="2021 – present",
            )
        ],
    )
    ids = listing_ids(resolver)
    assert "Simone Bitti" not in ids  # the subject is anchored, not up for merging
    resolver.merge([SameEntity(name="Vodafone", ids=[ids["Vodafone"], ids["Vodafone Italia"]])])
    graph = resolver.build()

    by_name = {e.name: e for e in graph.entities}
    assert graph.subject_id == by_name["Simone Bitti"].id == "e0000"
    assert {"K8s", "Kubernetes"} & set(by_name)  # one merged node
    assert len([e for e in graph.entities if e.type == "DevOpsTool"]) == 1
    assert len([e for e in graph.entities if e.type == "Organization"]) == 1
    types = [(r.type, r.source, r.target) for r in graph.relations]
    assert types == [
        ("WORKS_AT", "e0000", by_name["Vodafone"].id)
    ]  # invalid direction dropped, contradiction resolved
    assert set(graph.chunk_entities["c2"]) >= {"e0000", by_name["Vodafone"].id}


@pytest.mark.parametrize(
    ("a", "b", "merges"),
    [
        ("Neo4j Certified Professional", "Neo4j 5 Certified Professional", True),
        ("Cypher Fundamentals", "Neo4j Cypher Fundamentals", True),
        ("OAuth 2.0", "OAuth2 protocol", True),
        ("Bot Framework 3", "Bot Framework 4", False),
        ("GPT-4.1", "GPT-4", False),
    ],
)
def test_names_with_contradicting_versions_never_merge(a: str, b: str, merges: bool) -> None:
    resolver = EntityResolver("Simone Bitti")
    resolver.add("c1", [ExtractedEntity(name=n, type="Technology", description="") for n in (a, b)], [])
    resolver.merge([SameEntity(name=a, ids=list(listing_ids(resolver).values()))])
    assert len(resolver.build().entities) == (1 if merges else 2)


def test_resolver_applies_the_duplicates_found_by_the_llm() -> None:
    def entity(name: str, type_: str) -> ExtractedEntity:
        return ExtractedEntity(name=name, type=type_, description=f"About {name}.")

    def relation(source: str, type_: str, target: str) -> ExtractedRelation:
        return ExtractedRelation(source=source, type=type_, target=target, description="", period=None)

    resolver = EntityResolver("Simone Bitti")
    repo, letter = "azure-devops-skillflow", "SkillFlow"
    resolver.add(
        "c1",
        [entity(repo, "PersonalProject"), entity("RAG", "Concept"), entity("Bot Framework 3", "Framework")],
        [relation("Simone Bitti", "BUILT", repo), relation(repo, "IMPLEMENTS", "RAG")],
    )
    resolver.add("c2", [entity(repo, "PersonalProject"), entity("Simone Bitti", "Person")], [])
    resolver.add(
        "c3",
        [
            entity(letter, "PersonalProject"),
            entity("Retrieval-augmented generation", "Concept"),
            entity("Bot Framework 4", "Framework"),
            entity("Simone Bitti", "Person"),
        ],
        [
            relation("Simone Bitti", "BUILT", letter),
            relation(letter, "IMPLEMENTS", "Retrieval-augmented generation"),
        ],
    )
    ids = listing_ids(resolver)
    resolver.merge(
        [
            SameEntity(name=letter, ids=[ids[repo], ids[letter]]),
            SameEntity(name="Not one of the names", ids=[ids["RAG"], ids["Retrieval-augmented generation"]]),
            SameEntity(name="Bot Framework", ids=[ids["Bot Framework 3"], ids["Bot Framework 4"]]),
            SameEntity(name="RAG", ids=[ids["RAG"], 999, -1]),
        ]
    )
    graph = resolver.build()

    by_name = {e.name: e for e in graph.entities}
    assert set(by_name) == {"Simone Bitti", letter, "RAG", "Bot Framework 3", "Bot Framework 4"}
    project = by_name[letter]  # the name chosen by the LLM wins over the more frequent one
    assert project.aliases == [repo] and project.chunk_ids == ["c1", "c2", "c3"]
    assert [(r.type, r.target, r.chunk_ids) for r in graph.relations] == [
        ("BUILT", project.id, ["c1", "c3"]),
        ("IMPLEMENTS", by_name["RAG"].id, ["c1", "c3"]),
    ]
    assert all(project.id in graph.chunk_entities[c] for c in ("c1", "c2", "c3"))


def test_bundle_roundtrip(tmp_path: Path, bundle) -> None:
    path = tmp_path / "bundle.zip"
    write_bundle(bundle, path)
    loaded = read_bundle(path.read_bytes())
    assert loaded.manifest == bundle.manifest
    assert loaded.profile == bundle.profile
    assert len(loaded.chunks) == 3 and loaded.cv_pdf == bundle.cv_pdf
    assert np.allclose(loaded.chunk_vectors, bundle.chunk_vectors, atol=1e-3)


def test_hybrid_search_and_graph_expansion(kb: KnowledgeBase) -> None:
    queries = ["Where does Simone work now?", "Vodafone"]
    passages = kb.search(queries, fake_vectors(queries), hints=["vodafone"], hint_vectors=None)
    assert passages[0].chunk.id == "c0000"
    graph = kb.expand(passages[:1])
    assert any("WORKS_AT" in fact and "Vodafone" in fact for fact in graph.facts)
    assert {e.name for e in graph.entities} >= {"Vodafone", "LangGraph"}
    assert [p.chunk.id for p in graph.related] == ["c0002"]  # shares LangGraph and Azure
    assert kb.search(["Xamarin"], None)[0].chunk.id == "c0001"  # BM25-only path


def test_graph_payload(kb: KnowledgeBase) -> None:
    payload = kb.graph()
    subject = next(n for n in payload["nodes"] if n["subject"])
    assert subject["name"] == "Simone Bitti" and subject["degree"] == 3
    assert {n["id"]: n for n in payload["nodes"]}["e0006"]["sources"] == ["github"]
    assert len(payload["links"]) == 5


async def test_store_prefers_a_local_bundle_over_the_blob(tmp_path: Path, bundle) -> None:
    blob = "https://example.blob.core.windows.net/knowledge/bundle.zip"
    local = tmp_path / "bundle.zip"
    write_bundle(bundle, local)
    store = KnowledgeStore(config.Settings(_env_file=None, knowledge_path=local, knowledge_blob_url=blob))
    await store.load()
    assert store.current is not None and store.current.manifest.built_at == bundle.manifest.built_at
    remote = KnowledgeStore(
        config.Settings(_env_file=None, knowledge_path=tmp_path / "missing.zip", knowledge_blob_url=blob)
    )
    assert remote._blob_url == blob
