"""Where the knowledge bundle lives: a local file in development, Azure Blob Storage in Azure.

The API polls the blob ETag and hot-swaps the in-memory index when a new bundle is
uploaded, so refreshing the knowledge never needs a redeploy.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path

from .config import Settings
from .knowledge import KnowledgeBase, read_bundle

log = logging.getLogger(__name__)


class KnowledgeStore:
    def __init__(self, settings: Settings) -> None:
        self._path: Path = settings.knowledge_path
        # a local bundle (development, after `askmycv ingest`) wins over the blob; containers never have one
        self._blob_url = "" if self._path.exists() else settings.knowledge_blob_url
        self._interval = settings.knowledge_refresh_seconds
        self._etag: str | None = None
        self.current: KnowledgeBase | None = None

    @classmethod
    def from_knowledge(cls, settings: Settings, knowledge: KnowledgeBase) -> KnowledgeStore:
        store = cls(settings)
        store.current = knowledge
        return store

    async def load(self) -> None:
        """Load the bundle once. A missing bundle is not fatal: the API answers 503 until one exists."""
        try:
            if self._blob_url:
                await self._load_blob()
            elif self._path.exists():
                self.current = KnowledgeBase(read_bundle(self._path.read_bytes()))
                log.info("knowledge loaded from %s", self._path)
            else:
                log.warning("no knowledge bundle at %s and KNOWLEDGE_BLOB_URL is not set", self._path)
        except Exception:
            log.exception("failed to load the knowledge bundle")

    async def refresh_forever(self) -> None:
        while self._blob_url:
            await asyncio.sleep(self._interval)
            try:
                await self._load_blob()
            except Exception:
                log.exception("knowledge refresh failed")

    async def _load_blob(self) -> None:
        from azure.core.exceptions import ResourceNotFoundError
        from azure.identity.aio import DefaultAzureCredential
        from azure.storage.blob.aio import BlobClient

        async with DefaultAzureCredential() as credential:
            async with BlobClient.from_blob_url(self._blob_url, credential=credential) as blob:
                try:
                    properties = await blob.get_blob_properties()
                except ResourceNotFoundError:
                    log.warning("knowledge blob not found yet: %s", self._blob_url)
                    return
                if properties.etag == self._etag and self.current is not None:
                    return
                data = await (await blob.download_blob()).readall()
        knowledge = KnowledgeBase(read_bundle(data))
        self.current, self._etag = knowledge, properties.etag
        log.info("knowledge loaded from blob (built %s)", knowledge.manifest.built_at)


def upload_bundle(path: Path, blob_url: str) -> None:
    """Upload a bundle with the caller's Entra identity (needs Storage Blob Data Contributor)."""
    from azure.identity import DefaultAzureCredential
    from azure.storage.blob import BlobClient, ContentSettings

    blob = BlobClient.from_blob_url(blob_url, credential=DefaultAzureCredential())
    with path.open("rb") as data:
        blob.upload_blob(
            data, overwrite=True, content_settings=ContentSettings(content_type="application/zip")
        )
