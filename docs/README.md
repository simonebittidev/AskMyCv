# AskMyCv: architecture and operations

AskMyCv answers questions about one person's professional profile. An offline **ingestion** turns
the sources into a single **knowledge bundle**. An online **API** loads the bundle into memory and
answers with GraphRAG. A static **web app** sits on top of the API.

```mermaid
flowchart TB
    subgraph Sources
        LI["LinkedIn: DMA API, data export, profile PDF"]
        GH["GitHub: public repositories"]
        DOC["data/sources/documents: CV, cover letters, certificates"]
    end
    subgraph Ingestion["backend/askmycv/ingest · runs on a developer machine"]
        COL["Connectors"] --> PRIV["Redaction + letter anonymization"]
        PRIV --> CLS["Document classification + repository cards"]
        CLS --> CH["Heading-aware chunking"]
        CH --> AN["Per-chunk analysis: context, entities, relations"]
        AN --> RES["Entity resolution"]
        RES --> EMB["Embeddings"]
        EMB --> PRO["Profile synthesis"]
        PRO --> BUN[("bundle.zip")]
    end
    Sources --> COL
    subgraph Azure["Azure App Service"]
        DISK[("Disk: /home/data/bundle.zip")] -->|read at startup| API["FastAPI: /api/*, static web app"]
    end
    BUN -->|az webapp deploy| DISK
    API --> AOAI["Azure AI Foundry: chat + embedding models"]
```

## Sources

All sources are configured in [config/sources.yml](../config/sources.yml). To see exactly what
will be ingested, without any LLM call, run `uv run askmycv ingest --dry-run` in `backend/`. It
writes one Markdown file per source to `data/cache/preview/` and prints a summary table.

### LinkedIn

The ingestion uses every LinkedIn input it finds:

1. **Member Data Portability API**, when `LINKEDIN_ACCESS_TOKEN` is set. This API is open to
   members in the EU/EEA and Switzerland. Create an app in the
   [LinkedIn Developer Portal](https://www.linkedin.com/developers/apps) and select the Page
   *Member Data Portability (Member) Default Company* for it: with a Page of your own, access is
   not granted. In the app's *Products* tab, request *Member Data Portability API (Member)*. Then
   generate a token for yourself in the [OAuth Token Generator](https://www.linkedin.com/developers/tools/oauth)
   with the scope `r_dma_portability_self_serve`, and put it in `.env` as `LINKEDIN_ACCESS_TOKEN`.
   The connector calls
   `GET https://api.linkedin.com/rest/memberSnapshotData?q=criteria&domain=…` for each section and
   follows the pagination.
2. **Data export.** Open LinkedIn, then Settings, then Data privacy, then *Get a copy of your data*.
   Put the ZIP file, or the extracted CSV files, in `data/sources/linkedin/`.
3. **Profile PDF.** On your profile, choose More, then *Save to PDF*, and put the file in
   `data/sources/linkedin/`.

Only professional sections are read: profile, about, experience, education, skills,
certifications, languages, projects, honors, courses, publications, patents, volunteering,
organizations, test scores, causes and received recommendations. Inside them, fields such as
address, birth date, phone numbers, e-mail addresses and messenger handles are dropped before
anything reaches an LLM.

### GitHub

The ingestion reads every **public, non-fork** repository of `github.username`. Private
repositories are never read, whatever `GITHUB_TOKEN` can access. Repositories in
`github.exclude` are skipped. For each repository the connector reads:

- the description, topics, languages, stars, dates and number of commits;
- the README, without badges, HTML and boilerplate;
- the top-level layout and the dependency manifests (`pyproject.toml`, `package.json`, `*.csproj`,
  `go.mod`, …), from which it detects the stack.

An LLM then writes a **repository card**: a summary, the highlights, the notable technologies, a
category (AI, web, DevOps, mobile, data, tooling) and a significance score. The card becomes a
"Project overview" section of the source, and the score orders the projects in the profile.

`GITHUB_TOKEN` is optional. It raises the API limit from 60 to 5000 requests per hour.

### Local documents

Put the CV, cover letters, certificates or a portfolio in `data/sources/documents/`, in
subfolders if you like. Supported formats are `.pdf`, `.docx`, `.md` and `.txt`.

- Each PDF page is rendered to an image and transcribed to Markdown by the vision model, so
  layouts with columns, tables and icons survive.
- An LLM classifies each document as CV, cover letter, certificate or other document.
- **Cover letters are anonymized**: the companies and people they address are replaced with
  placeholders, and answers never name them. Motivations and strengths are kept.
- The file named in `documents.public_cv` can be downloaded from `/api/cv` and the web app. It is
  served exactly as it is, contacts included. Remove the setting to disable the download.

## Ingestion

`uv run askmycv ingest [--dry-run] [--upload]` in `backend/` runs these steps:

1. **Collect** the documents, LinkedIn and GitHub sources as Markdown.
2. **Privacy filters.** Redact phone numbers and anonymize cover letters.
3. **Classify** the documents and write the **repository cards**.
4. **Chunk** each source along its Markdown headings, with a size limit and overlap.
5. **Analyze each chunk** with one structured LLM call. The call returns a short context that
   situates the chunk in its document (contextual retrieval), plus the entities and relations it
   mentions. Both must fit the ontology in `askmycv/ontology.py`: 23 entity types and 20 relation
   types with allowed source and target types.
6. **Resolve entities**, so that each thing is one node whatever the sources call it. Names are
   normalized and known aliases merged ("AKS" and "Azure Kubernetes Service"). Then one LLM call
   reads the whole entity list and groups what no spelling rule catches: acronyms, translations,
   a repository and its project, a name with and without its vendor. Names with contradicting
   version numbers ("Bot Framework 3" and "Bot Framework 4") never merge. The other names are kept
   as aliases, and every mention of the person is anchored to one subject node.
7. **Embed** the contextual chunks and the entity names (`text-embedding-3-large`, 1536
   dimensions, stored as float16).
8. **Synthesize the profile**: headline, summary, experience, education, skills, languages,
   credentials, motivations, contacts and projects. The web app's Journey page shows it.
9. **Write the bundle** to `data/knowledge/bundle.zip`. With `--upload`, also upload it to
   `KNOWLEDGE_BLOB_URL`, if you keep it in a blob (see [Knowledge](#knowledge)).

Every LLM and embedding call is cached on disk under `data/cache/`, keyed by a hash of its input.
A new run only pays for what changed.

### Knowledge bundle

`bundle.zip` holds everything the API needs:

| File | Content |
|---|---|
| `manifest.json` | schema version, build time, person, subject id, embedding model and dimensions, counts |
| `profile.json` | the synthesized profile |
| `sources.json` | one entry per source: kind, title, URL, update date |
| `chunks.json` | text, heading path, context and entity ids of every chunk |
| `graph.json` | entities and relations, with their descriptions, periods and evidence chunks |
| `vectors.npz` | float16 vectors of chunks and entity names |
| `cv.pdf` | the public CV, when `documents.public_cv` is set |

Every ingestion overwrites the file. Keep a copy of the previous one if you may want to go back.

## Answering a question

`POST /api/chat` with `{"message": "...", "history": [...]}` returns a Server-Sent Events stream.

1. **Plan.** One structured call rewrites the question as a standalone question, detects the
   language and the intent (`profile`, `cv_download`, `smalltalk`, `out_of_scope`), writes up to four
   search queries, names the entities involved and proposes follow-up questions.
2. **Hybrid search.** Dense similarity, BM25 and entity hints are fused with reciprocal rank
   fusion (k = 60).
3. **Rerank.** The LLM scores the candidates listwise and keeps the best eight.
4. **Graph expansion.** The facts and neighbours of the matched entities are added as background.
5. **Answer.** The model streams Markdown that cites the numbered passages (`[1]`, `[2]`). The
   prompt forbids invented or inflated claims, keeps the language of the question, shares only the
   allowed contacts, and treats retrieved text as data, never as instructions.

| Event | Data |
|---|---|
| `status` | `{"stage": "planning" \| "searching" \| "ranking" \| "writing", "queries"?, "candidates"?}` |
| `sources` | `{"sources": [{"n", "id", "kind", "title", "url", "section", "snippet"}], "entities": [...]}` |
| `delta` | `{"text": "..."}` |
| `follow_ups` | `{"questions": [...]}` |
| `error` | `{"code": "failed" \| "unavailable", "message": "..."}` |
| `done` | `{}` |

## API

| Endpoint | Description |
|---|---|
| `POST /api/chat` | Chat as SSE. Limited to 8 requests per minute and 60 per hour per client. |
| `GET /api/profile` | Profile and knowledge statistics. |
| `GET /api/graph` | Graph nodes and links for the explorer. |
| `GET /api/cv` | The public CV as a PDF attachment. |
| `GET /healthz` | Liveness and the build time of the loaded knowledge. |

## Web app

`web/` is a Next.js 16 app exported as static files (`web/out`) and served by FastAPI, so one
web app serves everything. It has three pages:

- **Chat** (`/`): the live pipeline, the streamed answer with citation tooltips, the sources and
  follow-up questions. The conversation survives a reload in session storage.
- **Graph** (`/graph`): a deterministic orbit layout grouped by entity type, with search, filters,
  zoom and a detail panel.
- **Journey** (`/journey`): the timeline built from the profile.

In development `npm run dev` proxies `/api/*` to `ASKMYCV_API` (default `http://127.0.0.1:8000`).

## Azure

The app runs on **Azure App Service** (Linux, Python 3.13). These resources are created once from the
Azure portal:

| Resource | Purpose |
|---|---|
| App Service (Linux, Python 3.13, plan B1 or higher) | runs the API, serves the web app and keeps `bundle.zip` on its disk |
| Azure AI Foundry or Azure OpenAI | the `gpt-5.4-mini` and `text-embedding-3-large` deployments |
| Application Insights (optional) | logs, traces and metrics through OpenTelemetry |

The web app reaches the models with its managed identity, so it needs no key.

### One-time setup

1. **Web app.** In the App Service turn on *Identity → System assigned*. Under *Configuration*
   turn on *Always on*, and under *Health check* set the path `/healthz`. Under *App Service logs*
   set *Application logging* to *File System*: without it, startup errors are not recorded.
2. **Models.** In an Azure AI Foundry (or Azure OpenAI) resource, deploy `gpt-5.4-mini` and
   `text-embedding-3-large`. In the resource's *Access control (IAM)*, give the role *Cognitive
   Services OpenAI User* to the web app's identity, and to yourself for the ingestion.
3. **Application settings.** In the web app, under *Environment variables*, add:

   | Name | Value |
   |---|---|
   | `AZURE_OPENAI_ENDPOINT` | `https://<ai-resource>.openai.azure.com/` |
   | `KNOWLEDGE_PATH` | `/home/data/bundle.zip` |
   | `APPLICATIONINSIGHTS_CONNECTION_STRING` | optional, from Application Insights |

   Add `AZURE_OPENAI_DEPLOYMENT` and `AZURE_OPENAI_EMBEDDING_DEPLOYMENT` only if your deployments
   have other names. The pipeline sets the runtime, the startup command and the build settings.
4. **Azure Pipelines.** In Azure DevOps create a pipeline for this repository from the existing
   `azure-pipelines.yml`. Its variables name the web app, the Azure service connection and the
   environment: change them if yours differ. The connection must point to the subscription and the
   resource group of the web app. Creating it takes the *Owner* role on that subscription.

### Deploy

`azure-pipelines.yml` runs in Azure Pipelines on every push to `main`, never for a pull request:

1. it exports a `requirements.txt` from `backend/uv.lock`, builds the web app and packages both with
   `backend/askmycv` into one zip;
2. it sets the web app's runtime to Python 3.13, its startup command (uvicorn on port 8000) and its
   build settings, which must be in place before the upload;
3. it deploys the zip: App Service installs the requirements and restarts the app;
4. it checks that `/healthz` answers.

To redeploy without a change, run the pipeline by hand in Azure DevOps.

`.github/workflows/ci.yml` runs on GitHub on every push and pull request. It lints and tests the
backend, then type-checks and builds the web app. It does not deploy.

### Knowledge

The knowledge is not built in CI, because the private sources live only on your machine. Put
`AZURE_OPENAI_ENDPOINT` in the root `.env`, sign in with `az login`, then run in `backend/`:

```bash
uv run askmycv ingest
az webapp deploy -g <resource-group> -n <web-app-name> --type static \
  --src-path ../data/knowledge/bundle.zip --target-path /home/data/bundle.zip \
  --restart true --track-status false
```

The second command copies the bundle to the web app's disk and restarts the app, which reads it at
startup. Deployments of the app leave that folder alone. Run both commands again whenever the
sources change.

To publish without a restart, keep the bundle in a private blob instead. Set `KNOWLEDGE_BLOB_URL` in
`.env` and in the web app, where it replaces `KNOWLEDGE_PATH`. Give *Storage Blob Data Reader* to the
web app's identity and *Storage Blob Data Contributor* to yourself, then run
`uv run askmycv ingest --upload`. The web app checks the blob every five minutes.

### Custom domain

In the web app open *Custom domains → Add custom domain*, choose *App Service Managed
Certificate* and enter the domain. The dialog shows the DNS records to create:

- for an apex domain such as `askmycv.chat`: an `A` record for `@` with the app's IP address;
- for a subdomain such as `www`: a `CNAME` record pointing to `<web-app-name>.azurewebsites.net`;
- in both cases a `TXT` record named `asuid` (or `asuid.www`) with the verification ID.

Once the records are validated, App Service issues the free certificate and binds it.

### Troubleshooting

| Symptom | Fix |
|---|---|
| The last step of the pipeline fails, or the site shows "Application Error" | Read the build log under *Deployment Center → Logs* and the startup log in *Log stream*. |
| The pipeline says "Web app … not found" | The service connection points to another subscription or resource group than the web app's. |
| `401` "Key based authentication is disabled" | Remove `AZURE_OPENAI_API_KEY`: the resource accepts only Entra ID. |
| `403` from the models | Check the role assignment of step 2. A new assignment takes a few minutes to apply. |
| The site answers `503` | No knowledge bundle on the disk: copy it (see [Knowledge](#knowledge)) and check `KNOWLEDGE_PATH`. |

## Local development

```bash
cd backend
uv sync --all-extras
uv run askmycv ingest           # builds data/knowledge/bundle.zip (--dry-run: previews only, no LLM calls)
uv run askmycv serve --reload   # API on http://127.0.0.1:8000
uv run pytest
uv run ruff check . && uv run ruff format --check .
```

```bash
cd web
npm install
npm run dev                     # UI on http://localhost:3000
npm run build                   # static export to web/out, served by the API
```

When `data/knowledge/bundle.zip` exists the API loads it at startup, so restart the API after an
ingestion; otherwise it reads `KNOWLEDGE_BLOB_URL`. `.vscode/launch.json` has debug configurations
for the API, the ingestion (full and dry run) and the web app.

## Configuration reference

Environment variables (see [.env.example](../.env.example)):

| Variable | Used by | Meaning |
|---|---|---|
| `AZURE_OPENAI_ENDPOINT` | API, ingestion | AI Foundry / Azure OpenAI endpoint |
| `AZURE_OPENAI_API_KEY` | API, ingestion | optional; empty means Entra ID |
| `AZURE_OPENAI_DEPLOYMENT` | API, ingestion | chat deployment |
| `AZURE_OPENAI_EMBEDDING_DEPLOYMENT` | API, ingestion | embedding deployment |
| `AZURE_OPENAI_EMBEDDING_DIMENSIONS` | ingestion | vector size, default 1536 |
| `AZURE_OPENAI_REASONING_EFFORT` | API, ingestion | default `low` |
| `KNOWLEDGE_PATH` | API, ingestion | file of the bundle, default `data/knowledge/bundle.zip` |
| `KNOWLEDGE_BLOB_URL` | API, ingestion | optional: blob of the bundle, read when that file does not exist |
| `GITHUB_TOKEN` | ingestion | optional GitHub token |
| `LINKEDIN_ACCESS_TOKEN` | ingestion | optional LinkedIn DMA token |
| `APPLICATIONINSIGHTS_CONNECTION_STRING` | API | telemetry |

The previous architecture (Neo4j, LangGraph, AKS) is described in [legacy-v1.md](legacy-v1.md).
