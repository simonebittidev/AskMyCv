"""Runtime settings (environment variables) and ingestion sources (config/sources.yml)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Environment configuration. Names match the previous AskMyCv `.env` so it keeps working."""

    model_config = SettingsConfigDict(env_file=REPO_ROOT / ".env", extra="ignore")

    # Azure OpenAI / Foundry (v1 API). Without an API key the app authenticates with Entra ID
    # (managed identity in Azure, `az login` locally).
    azure_openai_endpoint: str = ""
    azure_openai_api_key: str = ""
    azure_openai_deployment: str = "gpt-5.4-mini"
    azure_openai_embedding_deployment: str = "text-embedding-3-large"
    azure_openai_embedding_dimensions: int = 1536
    # Sent as `reasoning.effort`; empty for models without reasoning support.
    azure_openai_reasoning_effort: str = "low"

    # Knowledge bundle: a file or, when it does not exist, a blob (read with managed identity).
    knowledge_path: Path = REPO_ROOT / "data" / "knowledge" / "bundle.zip"
    knowledge_blob_url: str = ""
    knowledge_refresh_seconds: int = 300

    # Static export of the web app, served by the API.
    web_dist: Path = REPO_ROOT / "web" / "out"

    # Ingestion credentials.
    github_token: str = ""
    linkedin_access_token: str = ""
    cache_dir: Path = REPO_ROOT / "data" / "cache"

    applicationinsights_connection_string: str = ""


@lru_cache
def get_settings() -> Settings:
    return Settings()


ContactKind = Literal["email", "linkedin", "github", "website"]


class GitHubSource(BaseModel):
    username: str
    include_forks: bool = False
    exclude: list[str] = Field(default_factory=list)


class LinkedInSource(BaseModel):
    # Official data export (ZIP or extracted CSVs) and/or the profile "Save to PDF".
    # LINKEDIN_ACCESS_TOKEN (Member Data Portability API) is used when set.
    path: Path = Path("data/sources/linkedin")


class DocumentsSource(BaseModel):
    # CV, cover letters, certificates, portfolio... (.pdf, .docx, .md, .txt)
    path: Path = Path("data/sources/documents")
    # File (relative to `path`) offered for download at /api/cv. None disables the download.
    public_cv: str | None = None


class Privacy(BaseModel):
    anonymize_letter_recipients: bool = True
    redact_phone_numbers: bool = True
    shareable_contacts: list[ContactKind] = Field(
        default_factory=lambda: ["email", "linkedin", "github", "website"]
    )


class SourcesConfig(BaseModel):
    person: str
    github: GitHubSource | None = None
    linkedin: LinkedInSource = Field(default_factory=LinkedInSource)
    documents: DocumentsSource = Field(default_factory=DocumentsSource)
    privacy: Privacy = Field(default_factory=Privacy)

    def resolve_paths(self, root: Path) -> SourcesConfig:
        """Make relative source folders relative to the repository root."""
        self.linkedin.path = (
            self.linkedin.path if self.linkedin.path.is_absolute() else root / self.linkedin.path
        )
        self.documents.path = (
            self.documents.path if self.documents.path.is_absolute() else root / self.documents.path
        )
        return self


def load_sources_config(path: Path) -> SourcesConfig:
    import yaml  # ingest extra

    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return SourcesConfig.model_validate(raw).resolve_paths(REPO_ROOT)
