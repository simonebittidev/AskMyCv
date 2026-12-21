"""Knowledge bundle compilation (needs the `ingest` extra)."""

from .pipeline import Ingestor, run_ingestion

__all__ = ["Ingestor", "run_ingestion"]
