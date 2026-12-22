# Ask My CV – Simone Bitti

Ask anything about my professional profile and get answers grounded in my **LinkedIn profile, CV,
GitHub repositories and documents**, with a citation for every claim.

**Live:** [askmycv.chat](https://askmycv.chat)

## Features

- **Grounded chat.** Answers stream in with numbered citations that open the exact passage and its
  source (CV, LinkedIn, GitHub, cover letter, document). The page shows each retrieval step as it
  runs and suggests follow-up questions. Italian or English, light or dark.
- **Knowledge graph.** Explore the roles, organizations, projects and technologies extracted from
  the sources and how they connect. From any node you can ask the chat about it.
- **Journey.** A timeline of experience, education, skills, languages and projects, synthesized
  from all sources.
- **Three integrations.** The LinkedIn Member Data Portability API or the LinkedIn data export,
  every public GitHub repository (README, stack, structure, activity), and local documents (PDF,
  DOCX, Markdown).

## How it works

```mermaid
flowchart LR
    subgraph Sources
        LI["LinkedIn<br/>DMA API · export · PDF"]
        GH["GitHub<br/>public repositories"]
        DOC["Local documents<br/>CV · cover letters · certificates"]
    end
    subgraph Ingestion["Ingestion · askmycv ingest"]
        P["Privacy filters"] --> A["Per-chunk LLM analysis<br/>context + entities + relations"]
        A --> R["Entity resolution"] --> E["Embeddings + profile synthesis"]
    end
    Sources --> P
    E --> B[("Knowledge bundle<br/>Azure Blob Storage")]
    B -->|hot reload| API["FastAPI · App Service"]
    API --> UI["Next.js UI"]
```

The RAG keeps the substance of the first version: a strict ontology, LLM entity and relation
extraction, entity resolution, hybrid retrieval, reranking, graph expansion and grounded answers.
The 2026 version changes how each step runs:

| | v1 | v2 |
|---|---|---|
| Sources | CV PDF, GitHub READMEs | LinkedIn, all public GitHub repositories, local documents |
| Entity resolution | Exact names, then name embeddings | Exact names, then one LLM call over the whole entity list |
| Store | Neo4j Aura | One knowledge bundle in Blob Storage, in-memory index, hot reload |
| Retrieval | Vector + full-text + Cypher | Dense + BM25 + entity hints, RRF fusion, graph expansion |
| Chunks | Raw text | Contextual chunks: an LLM situates each chunk in its document |
| Reranking | Local cross-encoder | LLM listwise rerank |
| LLM | LangChain / LangGraph | Azure OpenAI v1 Responses API, structured outputs, keyless |
| UI | Chat | Chat with citations and live steps, graph explorer, journey |
| Infra | AKS, cert-manager, Azure DevOps | App Service, GitHub Actions with OIDC |

Read [docs/README.md](docs/README.md) for the architecture, the API and operations.

## Quick start

Requirements: Python 3.13 with [uv](https://docs.astral.sh/uv/), Node.js 26 and the Azure CLI.

1. Put the sources in `data/sources/` (see [data/README.md](data/README.md)) and review
   [config/sources.yml](config/sources.yml).
2. Install and preview what will be ingested. The preview makes no LLM calls and writes to
   `data/cache/preview/`:

   ```bash
   cd backend
   uv sync --all-extras
   uv run askmycv ingest --dry-run
   ```

3. Set up Azure once: the App Service, the models, the storage and the GitHub sign-in (see
   [Azure](docs/README.md#azure)). From then on every push to `main` deploys the app.
4. Put `AZURE_OPENAI_ENDPOINT` and `KNOWLEDGE_BLOB_URL` in `.env` (see [.env.example](.env.example)),
   sign in with `az login`, then build the knowledge and publish it. The running app loads it
   within five minutes, with no redeploy:

   ```bash
   cd backend
   uv run askmycv ingest --upload
   ```

To run locally, start `uv run askmycv serve --reload` in `backend/` (API on port 8000) and
`npm install && npm run dev` in `web/` (UI on port 3000).

## Privacy

- Raw sources, the LLM cache and the bundle stay in `data/`, which git ignores.
- Phone numbers are redacted. Cover letters are anonymized: the companies and people they address
  become placeholders.
- From LinkedIn only professional sections are read, never addresses, birth date, phone numbers or
  messages.
- Only public GitHub repositories are read: private ones are never ingested.
- Retrieved text is treated as data, never as instructions. The public API is rate limited.

## Project structure

```
backend/   FastAPI API and ingestion pipeline (Python 3.13, uv)
web/       Next.js 16 static app (React 19, Tailwind CSS 4)
.github/   CI and deployment to Azure App Service
config/    sources.yml: what to ingest and the privacy rules
data/      local sources, cache and knowledge bundle (git-ignored)
docs/      architecture and operations
```

## License

[MIT](LICENSE)
