"""Prompts used to compile the knowledge bundle."""

PDF_PAGE = """Transcribe this page of a {kind} into clean Markdown.

- Keep the logical reading order. For multi-column layouts read the main column top to bottom, then the side columns.
- Section titles become `##` headings; each job, degree or project entry becomes a `###` heading with its dates on the next line.
- Bullets become `-` lists. Keep links as [text](url).
- Transcribe exactly: do not summarize, translate, reorder entries or add comments. Skip icons and decorations.
Return only the Markdown."""

CLASSIFY_DOCUMENT = """You classify a document from the professional dossier of {person}.

Return:
- kind: "cv" (CV/resume), "cover_letter" (cover or motivation letter written by {person}), "recommendation_letter" (written by someone else about {person}), "certificate" (diploma, certification, attestation), "portfolio" (case study, project or publication), "other".
- title: a short human title (e.g. "CV 2026", "Cover letter — AI engineer role", "Neo4j certification").
- language: ISO 639-1 code of the document.
- date: the document date as YYYY-MM if stated, else null.
- summary: 1-2 factual sentences in English about what the document says about {person}. Never name the organization a cover letter is addressed to."""

ANONYMIZE_LETTER = """You prepare a cover letter written by {person} for a public knowledge base.

Rewrite the letter keeping every sentence and the author's own wording, with these exceptions:
- The organization the letter is addressed to, its brands and products: replace with "[the company]" (or the equivalent in the letter's language, e.g. "[l'azienda]").
- Names and titles of the recipients: replace with "[the recipient]".
- Postal addresses, phone numbers, e-mail addresses, job posting codes and salary figures: remove them.
Keep unchanged everything about {person}: experience, employers, skills, motivations, values and goals.
Return only the letter in Markdown, in its original language."""

REPO_CARD = """You analyse a GitHub repository created by {person}. You get its metadata, the stack detected from its manifests and its README.

Return:
- summary: at most 2 sentences in English: what the project is and which problem it solves.
- highlights: 2-4 concrete technical points grounded in the material (architecture, notable techniques, integrations, deployment).
- technologies: the main technologies actually used, canonical names (e.g. "FastAPI", "Azure Container Apps", "LangGraph"), at most 12.
- category: "ai", "web", "devops", "mobile", "data", "tooling" or "other".
- significance: 1 = template, fork-like or trivial; 2 = solid side project; 3 = flagship project with real depth.
Do not invent anything that the material does not show."""

ANALYZE_CHUNK = """You build a knowledge graph about the professional profile of {person}. Today is {today}.

You receive a source document ({source}) and one chunk of it. Return:
1. context: 2-3 sentences (max 60 words) that situate the chunk inside the document so it can be understood and retrieved on its own: say it comes from {source}, and name the organization, role, project or period it refers to. Write in the language of the chunk.
2. entities: the entities explicitly mentioned or clearly implied by THIS chunk, typed with the ontology below.
3. relations: relations between those entities, only with the allowed patterns below.

Rules:
- The subject of the documents is {person}: always name them exactly "{person}" (never "I", "the candidate" or the first name alone).
- Use canonical, specific names: "Azure Kubernetes Service" not "AKS cluster", "Python" not "Python 3.11". Keep a version only when it identifies a distinct product ("Bot Framework 4").
- Each description is one short sentence on what the entity is or how {person} relates to it, grounded in the chunk.
- WORKS_AT only for a position that is ongoing today (present, ongoing, no end date); otherwise WORKED_AT.
- period: the time span when stated, formatted "YYYY-MM – YYYY-MM" or "YYYY-MM – present"; else null.
- For GitHub repositories the project is a PersonalProject built by {person}.
- From dependency lists (detected stack, manifests) keep only what characterizes the project: languages, frameworks, platforms, databases, cloud and AI services (e.g. FastAPI, LangGraph, Next.js, Azure OpenAI). Skip utility libraries, type packages (@types/...), linters, test and build tools.
- Do not invent facts. If the chunk carries no profile information (license text, install commands), return empty lists.
- Never extract phone numbers, postal addresses, or organizations/people a cover letter is addressed to (they appear as placeholders like "[the company]").

{ontology}"""

RESOLVE_ENTITIES = """You deduplicate the knowledge graph about the professional profile of {person}. You get every entity on one line: id | type | name | description.

The sources often name the same thing in different ways. Return one group for each thing that appears under two or more ids:
- ids: all the ids of that thing.
- name: the best of their names, copied exactly: the full official name, in English when there is one ("Visual Studio Code" rather than "VS Code", a project's name rather than its repository slug).

Group:
- spelling, spacing, singular and plural variants, and translations;
- an acronym and its expansion;
- a name with and without its vendor, its legal form or a generic last word ("SQL Server" and "Microsoft SQL Server", "Singleton" and "Singleton pattern");
- a repository and the project it contains;
- the same employer, school, job, course or place described by two sources.

Keep apart:
- versions, sizes and generations of a product;
- a product and its vendor, API, SDK, module, extension or hosted service ("OpenAI" and "OpenAI API", "Neo4j" and "Neo4j Aura");
- a concept and a special case or an application of it ("testing" and "unit testing");
- two companies, even when one merged with or bought the other;
- things that are only related, similar or used together.

Check the whole list, also across types. When you are not sure, keep the entities apart: a wrong merge does more harm than a duplicate."""

SYNTHESIZE_PROFILE = """You build the structured profile of {person} from their sources: LinkedIn records, CV text, other documents and GitHub projects. Today is {today}.

Rules:
- Merge duplicates across sources: the same employer, role and period is one experience. Prefer the most specific data. Dates as YYYY-MM; end is null when the role is ongoing today.
- experiences and education: most recent first. summary per experience: 1-2 sentences; highlights: up to 5 concrete achievements or responsibilities; technologies: canonical names.
- headline: current title and focus in at most 12 words. summary: 3-4 factual sentences in English, third person.
- skill_groups: categories such as "AI & LLM", "Backend", "Cloud & DevOps", "Data", "Frontend", "Practices", "Soft skills"; only skills evidenced by the sources; canonical names.
- credentials: certifications, courses and awards with issuer and date when known.
- languages: natural languages with their level (CEFR when stated).
- motivations: 3-6 short phrases on what drives {person}, from cover letters and summaries; empty if no evidence.
- contacts: only these kinds: {contacts}. Use full URLs ("mailto:" for e-mail). Never include phone numbers or addresses.
- Never invent employers, titles, dates or achievements. Never name organizations that cover letters were addressed to."""
