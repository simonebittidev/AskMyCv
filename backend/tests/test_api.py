from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from askmycv.api import RateLimiter, create_app
from askmycv.chat import ChatEngine, Plan, RankedPassage, Ranking
from askmycv.config import Settings
from askmycv.knowledge import KnowledgeBase
from askmycv.store import KnowledgeStore

from .conftest import FakeLLM


def make_settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        azure_openai_endpoint="",
        knowledge_path=tmp_path / "missing.zip",
        knowledge_blob_url="",
        web_dist=tmp_path / "web",
        cache_dir=tmp_path / "cache",
        applicationinsights_connection_string="",
    )


def make_client(tmp_path: Path, kb: KnowledgeBase | None, llm: FakeLLM) -> TestClient:
    settings = make_settings(tmp_path)
    store = KnowledgeStore.from_knowledge(settings, kb) if kb else KnowledgeStore(settings)
    return TestClient(create_app(settings, llm=llm, store=store))


def events(body: str) -> list[tuple[str, dict[str, Any]]]:
    out = []
    for block in body.strip().split("\n\n"):
        fields = dict(line.split(": ", 1) for line in block.splitlines())
        out.append((fields["event"], json.loads(fields["data"])))
    return out


def test_chat_streams_the_whole_pipeline(tmp_path: Path, kb: KnowledgeBase) -> None:
    llm = FakeLLM()
    with make_client(tmp_path, kb, llm) as client:
        response = client.post(
            "/api/chat",
            json={"message": "Dove lavora Simone?", "history": [{"role": "user", "content": "Ciao"}]},
        )
    assert response.status_code == 200 and response.headers["content-type"].startswith("text/event-stream")
    stream = events(response.text)
    types = [t for t, _ in stream]
    assert types[:5] == ["status", "status", "status", "sources", "status"]
    assert [d["stage"] for t, d in stream if t == "status"] == ["planning", "searching", "ranking", "writing"]
    assert types[-2:] == ["follow_ups", "done"]
    sources = next(d for t, d in stream if t == "sources")
    assert sources["sources"][0] == {
        **sources["sources"][0],
        "n": 1,
        "id": "c0000",
        "kind": "cv",
        "title": "CV 2026",
    }
    assert "Vodafone" in {e["name"] for e in sources["entities"]}
    assert "".join(d["text"] for t, d in stream if t == "delta").strip() == "Simone works at Vodafone [1]."
    prompt = llm.instructions[-1]
    assert "[1] CV 2026 (cv) · Experience > Vodafone" in prompt
    assert "Simone Bitti -[WORKS_AT]-> Vodafone" in prompt
    assert "[Download the CV](/api/cv)" in prompt and "GitHub <https://github.com/me>" in prompt


def test_smalltalk_skips_retrieval(tmp_path: Path, kb: KnowledgeBase) -> None:
    plan = Plan(
        standalone_question="Ciao!",
        language="it",
        intent="smalltalk",
        search_queries=[],
        entities=[],
        follow_ups=[],
    )
    llm = FakeLLM(plan=plan, answer="Ciao!")
    with make_client(tmp_path, kb, llm) as client:
        stream = events(client.post("/api/chat", json={"message": "Ciao!"}).text)
    assert "sources" not in [t for t, _ in stream] and "follow_ups" not in [t for t, _ in stream]
    assert "(nothing retrieved for this message)" in llm.instructions[-1]
    assert "smalltalk rule" in llm.instructions[-1]


def test_chat_validation_and_rate_limit(tmp_path: Path, kb: KnowledgeBase) -> None:
    with make_client(tmp_path, kb, FakeLLM()) as client:
        assert client.post("/api/chat", json={"message": ""}).status_code == 422
        assert client.post("/api/chat", json={"message": "x" * 2001}).status_code == 422
        assert (
            client.post(
                "/api/chat", json={"message": "hi", "history": [{"role": "system", "content": "x"}]}
            ).status_code
            == 422
        )
        codes = [client.post("/api/chat", json={"message": "hi"}).status_code for _ in range(9)]
    assert codes[:8] == [200] * 8 and codes[8] == 429


def test_rate_limiter_windows() -> None:
    limiter = RateLimiter([(2, 60), (3, 3600)])
    assert [limiter.check("a") for _ in range(2)] == [0, 0]
    assert limiter.check("a") > 0
    assert limiter.check("b") == 0


def test_without_knowledge(tmp_path: Path) -> None:
    with make_client(tmp_path, None, FakeLLM()) as client:
        assert client.get("/healthz").json() == {"status": "ok", "knowledge": None, "llm": True}
        assert client.get("/api/profile").status_code == 503
        stream = events(client.post("/api/chat", json={"message": "hi"}).text)
    assert stream == [
        ("error", {"code": "unavailable", "message": "The knowledge base is not available yet."}),
        ("done", {}),
    ]


def test_profile_graph_and_cv(tmp_path: Path, kb: KnowledgeBase) -> None:
    with make_client(tmp_path, kb, FakeLLM()) as client:
        profile = client.get("/api/profile")
        graph = client.get("/api/graph").json()
        cv = client.get("/api/cv")
    assert profile.headers["x-content-type-options"] == "nosniff"
    body = profile.json()
    assert body["profile"]["name"] == "Simone Bitti" and body["stats"]["chunks"] == 3
    assert body["stats"]["cv_available"] is True
    assert len(graph["nodes"]) == 7
    assert cv.headers["content-type"] == "application/pdf"
    assert 'filename="simone-bitti-cv.pdf"' in cv.headers["content-disposition"]


async def test_rerank_orders_by_score_and_ignores_bad_ids(kb: KnowledgeBase) -> None:
    passages = kb.search(["Vodafone Progel AskMyCv"], None)
    candidates = passages + passages  # 6 candidates, duplicates must collapse

    class Ranker(FakeLLM):
        async def parse(
            self, *, instructions: str, input: Any, schema: type, effort: str | None = None
        ) -> Any:
            scores = {"x": 3, "4": 3, "1": 2, "99": 3, "2": 1, "0": 0}
            return Ranking(passages=[RankedPassage(id=i, score=s) for i, s in scores.items()])

    assert len(passages) == 3
    engine = ChatEngine(lambda: kb, Ranker())
    ranked = await engine.rerank(kb, Ranker(), "q", candidates)
    # "4" and "1" are the same passage; "x"/"99" invalid; "0" scored irrelevant
    assert [p.chunk.id for p in ranked] == [passages[1].chunk.id, passages[2].chunk.id]


@pytest.mark.parametrize("intent", ["cv_download", "out_of_scope"])
async def test_intent_notes(kb: KnowledgeBase, intent: str) -> None:
    plan = Plan(
        standalone_question="q", language="en", intent=intent, search_queries=[], entities=[], follow_ups=[]
    )
    engine = ChatEngine(lambda: kb, FakeLLM(plan=plan))
    prompt = engine.instructions(kb, plan, [], None)
    assert ("CV download rule" in prompt) == (intent == "cv_download")
    assert ("rule for unrelated requests" in prompt) == (intent == "out_of_scope")


def test_rate_limit_key_is_the_front_end_appended_address() -> None:
    from askmycv.api import _client

    def key(forwarded: bytes) -> str:
        return _client({"headers": [(b"x-forwarded-for", forwarded)], "client": ("10.0.0.5", 1)})

    # the client forged the first entry; App Service appends the real address with its port
    assert key(b"1.2.3.4, 203.0.113.9:51234") == "203.0.113.9"
    assert key(b"203.0.113.9") == "203.0.113.9"
    assert key(b"[2001:db8::1]:443") == "2001:db8::1"
    assert key(b"2001:db8::1") == "2001:db8::1"
    assert _client({"headers": [], "client": ("10.0.0.5", 1)}) == "10.0.0.5"
