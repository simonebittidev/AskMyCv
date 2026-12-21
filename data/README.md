# data/

Local inputs and outputs of the ingestion. Everything here except this file is git-ignored:
your documents never reach the repository.

```
data/
├── sources/
│   ├── documents/   CV, cover letters, certificates, portfolio (.pdf .docx .md .txt)
│   └── linkedin/    LinkedIn export ZIP (or its CSVs) and/or the profile PDF
├── cache/           LLM cache and --dry-run previews (safe to delete)
└── knowledge/
    └── bundle.zip   compiled knowledge: profile, chunks, graph, embeddings
```
