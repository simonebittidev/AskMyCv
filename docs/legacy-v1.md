# ChatMyCv — Repository Documentation

## Overview

**ChatMyCv** (internally "AskMyCv") is a personal study project that turns a CV (PDF) and GitHub profile into an **interactive knowledge graph** you can query via a chat interface.

The system has two independent phases:

1. **Ingestion** — Documents (CV PDF + GitHub READMEs) are parsed, chunked, embedded and written into a Neo4j knowledge graph. This runs once (or whenever source material changes).
2. **Retrieval and Generation** — At query time, a hybrid search retrieves the most relevant passages from the graph, a reranker selects the best ones, and an LLM streams the final answer.

---

## Architecture

```mermaid
flowchart TB
    subgraph Sources["📄 Sources"]
        CV["CV PDF"]
        GH["GitHub Repositories"]
    end

    subgraph Ingestion["⚙️ Ingestion Pipeline (knwoledge_graph/)"]
        LOADER["Loaders<br/>PDFLoader / GitHubLoader"]
        CHUNK["Header-aware Chunking"]
        EMBED["Embedding<br/>Azure OpenAI text-embedding-3-large"]
        EXTRACT["Entity & Relation Extraction<br/>LLMEntityRelationExtractor"]
        RESOLVE["Entity Resolution<br/>Exact-match + Embedding"]
        NEO4J["Neo4j Aura<br/>Graph Database"]
    end

    subgraph Query["❓ Query Pipeline (app.py)"]
        SSE["SSE Endpoint<br/>/stream"]
        REWRITE["Question Rewriting<br/>LLMStructured Output"]
        RETRIEVE["Hybrid Retrieval<br/>Vector + Fulltext + Cypher Expansion"]
        RERANK["Cross-Encoder Reranker<br/>BAAI/bge-reranker-v2-m3"]
        GENERATE["Final Answer Generation<br/>Azure GPT"]
    end

    subgraph Frontend["🖥️ Frontend (client/)"]
        NEXT["Next.js 15 + React 19"]
        UI["Chat UI<br/>Tailwind CSS"]
        STREAM["SSE Streaming"]
    end

    CV --> LOADER
    GH --> LOADER
    LOADER --> CHUNK
    CHUNK --> EMBED
    EMBED --> EXTRACT
    EXTRACT --> RESOLVE
    RESOLVE --> NEO4J

    UI --> SSE
    SSE --> REWRITE
    REWRITE --> RETRIEVE
    RETRIEVE --> RERANK
    RERANK --> GENERATE
    GENERATE --> STREAM
    STREAM --> UI
```

---

## Ingestion Pipeline

The ingestion pipeline lives in `knwoledge_graph/` and is run once to populate the Neo4j database.

### Steps

```mermaid
flowchart LR
    A["1. Load Documents"] --> B["2. Chunk (header-aware)"]
    B --> C["3. Contextual Chunking<br/>LLM situates each chunk"]
    C --> D["4. Embed<br/>Azure OpenAI 3072-dim"]
    D --> E["5. Entity/Relation Extraction<br/>neo4j-graphrag"]
    E --> F["6. Write to Neo4j"]
    F --> G["7. Entity Resolution<br/>Merge duplicates"]
```

1. **Loading** — Two loaders: `PDFLoader` (for CV/cover letter PDFs) and `GitHubLoader` (fetches README content + repo metadata via GitHub API).
2. **Chunking** — Header-aware chunking with paragraph fallback. Contextual chunking uses an LLM to situate each chunk.
3. **Embedding** — Azure OpenAI `text-embedding-3-large` with 3072 dimensions.
4. **Extraction** — `LLMEntityRelationExtractor` performs strict entity and relation extraction against a predefined schema (~30 node types, ~25 relationship types).
5. **Writing** — `Neo4jWriter` persists the graph to Neo4j Aura.
6. **Resolution** — `SinglePropertyExactMatchResolver` merges duplicate `:__Entity__` nodes (exact-match then embedding-based).

### Schema

The knowledge graph schema (`knwoledge_graph/schema.py`) defines:

| Category | Node Types |
|---|---|
| **People & Orgs** | Person, Role, Organization, Location |
| **IT Tech** | ProgrammingLanguage, Framework, Database, CloudPlatform, DevOpsTool, Technology |
| **Skills** | Skill, Language, Proficiency |
| **Education** | Degree, Certification, Award |
| **Projects** | Project, PersonalProject, ProjectUrl, Activity |
| **Metadata** | Contact, DateRange |

Relationships include: `WORKS_AT`, `WORKED_AT`, `HAS_ROLE`, `HAS_SKILL`, `USES`, `DEPLOYED_ON`, `SPECIALIZES_IN`, `APPLIES`, `INVOLVED_IN`, etc.

---

## Retrieval Pipeline

The query pipeline is implemented in `app.py` and orchestrated with **LangGraph**.

```mermaid
flowchart TD
    USER["User Question"] --> REWRITE["Rewrite Question<br/>with Chat History Context"]
    REWRITE --> HYBRID["Hybrid Search<br/>Vector + Fulltext + Cypher Expansion"]
    HYBRID --> RERANK["Cross-Encoder Reranking<br/>BAAI/bge-reranker-v2-m3"]
    RERANK --> CONTEXT["Build Structured Context<br/>Deduplicated"]
    CONTEXT --> GENERATE["Generate Final Answer<br/>Azure GPT"]
    GENERATE --> STREAM["Stream via SSE<br/>to Frontend"]
```

1. **Question Rewriting** — The user's question is rewritten using chat history context for better retrieval (`rewrite_question` node).
2. **Hybrid Retrieval** — `CustomKnowledgeGraphRetriever` (extending `HybridCypherRetriever`) performs:
   - Vector similarity search on chunk embeddings
   - Fulltext search on chunk text
   - Cypher graph expansion to find related entities and chunks
3. **Reranking** — `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` reranks retrieved results.
4. **Context Assembly** — Results are structured, deduplicated, and assembled into a context block.
5. **Answer Generation** — Azure GPT generates the final answer using the context and is streamed to the frontend via Server-Sent Events.

### LangGraph State

```
State = {
    messages: Message[],
    history: Dict,
    rewritten_question: str,
    context: str,
    structered_data: Dict,
    structered_data_documents: List[str],
    unstructered_data: List[str],
    is_end: bool
}
```

---

## Project Structure

```
ChatMyCv/
├── app.py                          # FastAPI backend — SSE endpoint, LangGraph orchestration
├── prompts.py                      # Root-level LLM prompts (rewriting, final answer)
├── requirements.txt                # Python dependencies
├── config/
│   └── projects.yml                # GitHub repos to ingest
├── files/
│   └── simonebitticv.pdf           # User's CV (ingested source)
├── knwoledge_graph/                # Ingestion pipeline (note: typo in directory name)
│   ├── main.py                     # Entry point — runs async ingestion
│   ├── executors.py                # KnwoledgeGraphPipelineExecutor (embed → extract → write)
│   ├── loaders.py                  # PDFLoader, GitHubLoader
│   ├── schema.py                   # Strict schema: 30+ node types, 25+ relationships
│   ├── resolvers.py                # AzureEmbeddingResolver for entity merging
│   ├── github_source.py            # GitHub source loader implementation
│   ├── helpers.py                  # Utility functions (normalization, embeddings)
│   └── prompts.py                  # Ingestion-specific LLM prompts
├── retriever/
│   └── custom_retriever.py         # CustomKnowledgeGraphRetriever (hybrid search + reranking)
├── models/
│   └── llm_models.py               # LLM structured output schemas (e.g., RewrittenQuestion)
├── client/                         # Next.js frontend
│   ├── package.json                # Dependencies (Next.js 15, React 19, Tailwind)
│   ├── next.config.ts              # Next.js configuration
│   └── src/
│       ├── app/                    # Next.js App Router
│       │   ├── layout.tsx
│       │   ├── page.tsx
│       │   └── globals.css
│       └── components/
│           ├── chat.tsx            # Chat interface component
│           ├── error-alert.tsx     # Error display
│           ├── footer.tsx
│           └── navbar.tsx
├── manifests/                      # Kubernetes deployment manifests
│   ├── deployment.yml
│   ├── ingress.yml
│   └── service.yml
├── Dockerfile                      # Multi-stage build (Node frontend + Python backend)
├── azure_pipelines.yml             # Azure DevOps CI/CD pipeline
└── README.md                       # Project README
```

---

## Tech Stack

### Backend
| Technology | Purpose |
|---|---|
| **Python 3.11** | Runtime |
| **FastAPI** | REST API + SSE streaming |
| **Uvicorn + Gunicorn** | ASGI server (production) |
| **Neo4j Aura** | Cloud-hosted graph database |
| **neo4j-graphrag** | Hybrid retrieval with custom Cypher expansion |
| **LangChain** | LLM wrappers and prompt templates |
| **LangGraph** | Graph-based flow orchestration |
| **Azure OpenAI** | GPT generation, embeddings, entity extraction |
| **sentence-transformers** | Cross-encoder reranker |
| **APScheduler** | Keeps Neo4j Aura free-tier instance alive (ping every 20 min) |

### Frontend
| Technology | Purpose |
|---|---|
| **Next.js 15** | React framework (App Router) |
| **React 19** | UI library |
| **Tailwind CSS 4** | Styling |
| **React Markdown** | Rendering LLM responses |
| **SSE** | Streaming server-sent events |

### Infrastructure
| Technology | Purpose |
|---|---|
| **Docker** | Multi-stage container builds |
| **Kubernetes** | Deployment (deployment, service, ingress) |
| **Azure DevOps** | CI/CD pipelines |
| **Let's Encrypt** | TLS certificates (K8s Ingress) |

---

## Getting Started

### Prerequisites
- Python 3.11
- Node.js 20
- Neo4j Aura instance (free tier supported)
- Azure OpenAI resource (GPT + Embeddings deployments)
- GitHub personal access token (for repository ingestion)

### Backend Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Create a `.env` file with:
```
NEO4J_URI=your_neo4j_uri
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=your_password
AZURE_OPENAI_ENDPOINT=your_endpoint
AZURE_OPENAI_API_KEY=your_key
AZURE_OPENAI_DEPLOYMENT=gpt-deployment-name
AZURE_OPENAI_EMBEDDING_DEPLOYMENT=embedding-deployment-name
AZURE_OPENAI_API_VERSION=api-version
AZURE_OPENAI_EMBEDDING_DIMENSIONS=3072
GITHUB_TOKEN=your_github_token
```

Run the backend:
```bash
uvicorn app:app --host 0.0.0.0 --port 5005
```

### Ingestion

```bash
source .venv/bin/activate
python knwoledge_graph/main.py
```

This will:
1. Load PDF documents from `files/`
2. Fetch README content from repos in `config/projects.yml`
3. Build and persist the knowledge graph to Neo4j

### Frontend Setup

```bash
cd client
npm install
npm run dev
```

---

## Key Files Reference

| File | Description |
|---|---|
| `app.py` | Main FastAPI app — SSE streaming endpoint, LangGraph state machine, health check, CV download |
| `knwoledge_graph/main.py` | Ingestion entry point — async pipeline runner |
| `knwoledge_graph/schema.py` | Strict graph schema — 30+ node types, 25+ relationships, extraction patterns |
| `knwoledge_graph/executors.py` | Pipeline executor — orchestrates embed → extract → write → resolve |
| `retriever/custom_retriever.py` | Hybrid retriever — vector + fulltext + Cypher expansion + reranking |
| `models/llm_models.py` | Pydantic schemas for structured LLM output (question rewriting) |
| `config/projects.yml` | Configurable list of GitHub repos to ingest |
| `client/src/components/chat.tsx` | Chat UI component |
