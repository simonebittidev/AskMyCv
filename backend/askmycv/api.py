"""HTTP API: chat (SSE), profile, knowledge graph, CV download and the static web app.

Run with: uvicorn askmycv.api:create_app --factory --proxy-headers --forwarded-allow-ips '*'
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections import defaultdict, deque
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import fastapi
from fastapi import HTTPException, Request
from fastapi.responses import Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from .chat import ChatEngine, Turn
from .config import Settings, get_settings
from .knowledge import KnowledgeBase
from .llm import LLM, AzureOpenAILLM
from .store import KnowledgeStore

log = logging.getLogger("askmycv")


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    history: list[Turn] = Field(default_factory=list, max_length=20)


class RateLimiter:
    """Sliding-window limits per client IP. In memory: one replica is plenty for this traffic,
    and losing the counters on restart is harmless."""

    def __init__(self, rules: list[tuple[int, float]]) -> None:
        self.rules = rules
        self.window = max(w for _, w in rules)
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def check(self, key: str) -> float:
        """Record a hit and return 0, or the seconds to wait when a limit is exceeded."""
        now = time.monotonic()
        hits = self._hits[key]
        while hits and now - hits[0] > self.window:
            hits.popleft()
        for limit, window in self.rules:
            recent = [t for t in hits if now - t <= window]
            if len(recent) >= limit:
                return window - (now - recent[0])
        hits.append(now)
        if len(self._hits) > 20000:
            for stale in [k for k, v in self._hits.items() if not v]:
                del self._hits[stale]
        return 0.0


class SecurityHeaders:
    """Security headers on every response."""

    HEADERS = [
        (b"x-content-type-options", b"nosniff"),
        (b"referrer-policy", b"strict-origin-when-cross-origin"),
        (b"x-frame-options", b"DENY"),
        (b"permissions-policy", b"camera=(), microphone=(), geolocation=()"),
    ]

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                message.setdefault("headers", [])
                message["headers"] = list(message["headers"]) + self.HEADERS
            await send(message)

        await self.app(scope, receive, send_with_headers)


def _client(scope: Scope) -> str:
    """Rate-limit key. The App Service front end appends the real client address as the LAST
    X-Forwarded-For entry, with the port; earlier entries come from the client and can be forged."""
    for name, value in scope.get("headers") or []:
        if name == b"x-forwarded-for":
            last = value.decode("latin-1").split(",")[-1].strip()
            if last:
                return _without_port(last)
    client = scope.get("client")
    return client[0] if client else "unknown"


def _without_port(address: str) -> str:
    """Drop the port: "203.0.113.9:51234" -> "203.0.113.9", "[2001:db8::1]:443" -> "2001:db8::1".
    A bare IPv6 address is returned unchanged."""
    if address.startswith("["):
        return address[1:].split("]", 1)[0]
    host, sep, port = address.rpartition(":")
    return host if sep and port.isdigit() and ":" not in host else address


def configure_telemetry(settings: Settings) -> None:
    if settings.applicationinsights_connection_string:
        from azure.monitor.opentelemetry import configure_azure_monitor

        configure_azure_monitor(
            connection_string=settings.applicationinsights_connection_string, logger_name="askmycv"
        )


def create_app(
    settings: Settings | None = None, *, llm: LLM | None = None, store: KnowledgeStore | None = None
) -> fastapi.FastAPI:
    settings = settings or get_settings()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    configure_telemetry(settings)
    if llm is None and settings.azure_openai_endpoint:
        llm = AzureOpenAILLM(settings)
    store = store or KnowledgeStore(settings)
    engine = ChatEngine(lambda: store.current, llm)

    @asynccontextmanager
    async def lifespan(_: fastapi.FastAPI) -> AsyncIterator[None]:
        if store.current is None:
            await store.load()
        refresher = asyncio.create_task(store.refresh_forever())
        yield
        refresher.cancel()

    app = fastapi.FastAPI(
        title="AskMyCv",
        version="2.0.0",
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url="/api/openapi.json",
    )
    app.add_middleware(SecurityHeaders)
    chat_limiter = RateLimiter([(8, 60), (60, 3600)])

    def knowledge() -> KnowledgeBase:
        if store.current is None:
            raise HTTPException(503, "The knowledge base is not loaded yet.")
        return store.current

    @app.get("/healthz", include_in_schema=False)
    async def health() -> dict[str, Any]:
        current = store.current
        return {
            "status": "ok",
            "knowledge": current.manifest.built_at if current else None,
            "llm": llm is not None,
        }

    @app.get("/api/profile")
    async def profile() -> dict[str, Any]:
        kb = knowledge()
        return {"profile": kb.profile.model_dump(), "stats": kb.stats()}

    @app.get("/api/graph")
    async def graph() -> dict[str, Any]:
        return knowledge().graph()

    @app.get("/api/cv")
    async def cv() -> Response:
        pdf = knowledge().bundle.cv_pdf
        if not pdf:
            raise HTTPException(404, "CV not available")
        filename = knowledge().manifest.person.lower().replace(" ", "-") + "-cv.pdf"
        return Response(
            pdf,
            media_type="application/pdf",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    @app.post("/api/chat")
    async def chat(body: ChatRequest, request: Request) -> StreamingResponse:
        wait = chat_limiter.check(_client(request.scope))
        if wait:
            raise HTTPException(
                429, "Too many questions, please slow down.", headers={"Retry-After": str(int(wait) + 1)}
            )

        async def events() -> AsyncIterator[str]:
            async for event in engine.run(body.message.strip(), body.history):
                yield f"event: {event.type}\ndata: {json.dumps(event.data, ensure_ascii=False)}\n\n"

        return StreamingResponse(
            events(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"},
        )

    if settings.web_dist.exists():
        app.mount("/", StaticFiles(directory=settings.web_dist, html=True), name="web")
    else:
        log.warning("web app not found at %s (build it with `npm run build` in web/)", settings.web_dist)
    return app
