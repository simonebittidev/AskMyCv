"""Azure OpenAI client (v1 API): structured outputs, streaming, embeddings and vision.

Authentication is keyless by default: managed identity in Azure, `az login` on a laptop.
An API key is used only when AZURE_OPENAI_API_KEY is set.
"""

from __future__ import annotations

import base64
from collections.abc import AsyncIterator
from typing import Any, Protocol, TypeVar

import numpy as np
from openai import AsyncOpenAI
from pydantic import BaseModel

from .config import Settings

T = TypeVar("T", bound=BaseModel)

COGNITIVE_SERVICES_SCOPE = "https://cognitiveservices.azure.com/.default"


class LLM(Protocol):
    """What the ingestion pipeline and the chat engine need from a model provider."""

    async def parse(
        self, *, instructions: str, input: str | list[Any], schema: type[T], effort: str | None = None
    ) -> T: ...

    async def text(self, *, instructions: str, input: str | list[Any], effort: str | None = None) -> str: ...

    def stream(self, *, instructions: str, input: str | list[Any]) -> AsyncIterator[str]: ...

    async def embed(self, texts: list[str], dimensions: int | None = None) -> np.ndarray: ...


class AzureOpenAILLM:
    def __init__(self, settings: Settings) -> None:
        if not settings.azure_openai_endpoint:
            raise RuntimeError("AZURE_OPENAI_ENDPOINT is not set")
        base_url = settings.azure_openai_endpoint.rstrip("/") + "/openai/v1/"
        headers: dict[str, str] = {}
        if settings.azure_openai_api_key:
            api_key: Any = settings.azure_openai_api_key
            headers["api-key"] = settings.azure_openai_api_key
        else:
            from azure.identity.aio import DefaultAzureCredential, get_bearer_token_provider

            api_key = get_bearer_token_provider(DefaultAzureCredential(), COGNITIVE_SERVICES_SCOPE)
        self._client = AsyncOpenAI(
            base_url=base_url, api_key=api_key, default_headers=headers, max_retries=5, timeout=180
        )
        self.model = settings.azure_openai_deployment
        self.embedding_model = settings.azure_openai_embedding_deployment
        self.dimensions = settings.azure_openai_embedding_dimensions
        self.effort = settings.azure_openai_reasoning_effort

    def _options(self, effort: str | None) -> dict[str, Any]:
        effort = effort or self.effort
        # store=False: prompts contain personal data, nothing is kept server-side.
        return {"model": self.model, "store": False, **({"reasoning": {"effort": effort}} if effort else {})}

    async def parse(
        self, *, instructions: str, input: str | list[Any], schema: type[T], effort: str | None = None
    ) -> T:
        response = await self._client.responses.parse(
            instructions=instructions, input=input, text_format=schema, **self._options(effort)
        )
        if response.output_parsed is None:
            raise RuntimeError(f"model returned no {schema.__name__}")
        return response.output_parsed

    async def text(self, *, instructions: str, input: str | list[Any], effort: str | None = None) -> str:
        response = await self._client.responses.create(
            instructions=instructions, input=input, **self._options(effort)
        )
        return response.output_text

    async def stream(self, *, instructions: str, input: str | list[Any]) -> AsyncIterator[str]:
        async with self._client.responses.stream(
            instructions=instructions, input=input, **self._options(None)
        ) as events:
            async for event in events:
                if event.type == "response.output_text.delta":
                    yield event.delta

    async def embed(self, texts: list[str], dimensions: int | None = None) -> np.ndarray:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), 256):
            batch = [t[:8000] or " " for t in texts[start : start + 256]]
            response = await self._client.embeddings.create(
                model=self.embedding_model, input=batch, dimensions=dimensions or self.dimensions
            )
            vectors.extend(item.embedding for item in response.data)
        return normalize(np.asarray(vectors, dtype=np.float32).reshape(len(vectors), -1))


def normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.clip(norms, 1e-12, None)


def image_input(prompt: str, png: bytes) -> list[dict[str, Any]]:
    """A Responses API user message with one image and an instruction."""
    data_url = "data:image/png;base64," + base64.b64encode(png).decode()
    return [
        {
            "role": "user",
            "content": [
                {"type": "input_image", "image_url": data_url, "detail": "high"},
                {"type": "input_text", "text": prompt},
            ],
        }
    ]
