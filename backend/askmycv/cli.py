"""Command line: `askmycv ingest | upload | serve`."""

from __future__ import annotations

import argparse
import asyncio
import logging
from pathlib import Path

from .config import REPO_ROOT, get_settings, load_sources_config


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="askmycv", description="AskMyCv: GraphRAG over LinkedIn, GitHub and local documents"
    )
    commands = parser.add_subparsers(dest="command", required=True)

    ingest = commands.add_parser("ingest", help="build the knowledge bundle from config/sources.yml")
    ingest.add_argument("--config", type=Path, default=REPO_ROOT / "config" / "sources.yml")
    ingest.add_argument(
        "--dry-run", action="store_true", help="collect sources and write previews, no LLM calls"
    )
    ingest.add_argument("--upload", action="store_true", help="upload the bundle to KNOWLEDGE_BLOB_URL")

    commands.add_parser("upload", help="upload the existing bundle to KNOWLEDGE_BLOB_URL")

    serve = commands.add_parser("serve", help="run the API and the web app")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--reload", action="store_true")

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    settings = get_settings()

    if args.command == "ingest":
        from .ingest import run_ingestion
        from .llm import AzureOpenAILLM

        config = load_sources_config(args.config)
        llm = None if args.dry_run else AzureOpenAILLM(settings)
        asyncio.run(run_ingestion(settings, config, llm, dry_run=args.dry_run, upload=args.upload))
    elif args.command == "upload":
        from .store import upload_bundle

        if not settings.knowledge_blob_url:
            parser.error("KNOWLEDGE_BLOB_URL is not set")
        upload_bundle(settings.knowledge_path, settings.knowledge_blob_url)
        print(f"Uploaded {settings.knowledge_path} to {settings.knowledge_blob_url}")
    else:
        import uvicorn

        uvicorn.run(
            "askmycv.api:create_app",
            factory=True,
            host=args.host,
            port=args.port,
            reload=args.reload,
            proxy_headers=True,
            forwarded_allow_ips="*",
        )


if __name__ == "__main__":
    main()
