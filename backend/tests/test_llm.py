from __future__ import annotations

import httpx
import pytest
from azure.core.credentials import AccessTokenInfo

from askmycv.config import Settings
from askmycv.llm import AzureOpenAILLM


async def test_without_an_api_key_the_client_signs_in_with_entra_id(monkeypatch: pytest.MonkeyPatch) -> None:
    async def get_token_info(self, *scopes: str, **kwargs) -> AccessTokenInfo:
        assert scopes == ("https://cognitiveservices.azure.com/.default",)
        return AccessTokenInfo("entra-token", 4102444800)

    def azure(request: httpx.Request) -> httpx.Response:
        assert request.headers["authorization"] == "Bearer entra-token"
        data = [{"object": "embedding", "index": 0, "embedding": [3.0, 4.0]}]
        usage = {"prompt_tokens": 1, "total_tokens": 1}
        return httpx.Response(200, json={"object": "list", "model": "m", "data": data, "usage": usage})

    monkeypatch.setattr("azure.identity.aio.DefaultAzureCredential.get_token_info", get_token_info)
    settings = Settings(
        _env_file=None, azure_openai_endpoint="https://example.openai.azure.com", azure_openai_api_key=""
    )
    llm = AzureOpenAILLM(settings)
    llm._client = llm._client.with_options(
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(azure))
    )

    vectors = await llm.embed(["hello"], dimensions=2)

    assert vectors[0].tolist() == pytest.approx([0.6, 0.8])
