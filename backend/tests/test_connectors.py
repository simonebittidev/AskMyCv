from __future__ import annotations

import json
import zipfile
from pathlib import Path

import httpx
import pytest

from askmycv.config import GitHubSource
from askmycv.connectors.documents import collect_documents, docx_to_markdown, kind_hint
from askmycv.connectors.github import collect_github, detect_stack, pick_manifests
from askmycv.connectors.linkedin import LinkedInError, collect_linkedin, fetch_snapshot, parse_csv

POSITIONS = 'Company Name,Title,Description,Location,Started On,Finished On\nVodafone,Senior Software Engineer,"AI chatbots\nwith LangGraph",Milan,Nov 2021,\nProgel,FullStack Developer,Web apps,,Sep 2015,Sep 2019\n'
PROFILE = "First Name,Last Name,Headline,Summary,Birth Date,Address,Websites\nSimone,Bitti,Senior Software Engineer,Builds AI systems,1 Jan 1990,Via Roma 1,[PORTFOLIO:https://www.linkedin.com/in/simone-bitti]\n"


def write_export(folder: Path) -> None:
    folder.mkdir(parents=True)
    with zipfile.ZipFile(folder / "Basic_LinkedInDataExport_12-20-2026.zip", "w") as zf:
        zf.writestr("Profile.csv", PROFILE)
        zf.writestr("Positions.csv", POSITIONS)
        zf.writestr("Skills.csv", "Name\nPython\nAzure\n")
        zf.writestr(
            "Recommendations_Received.csv",
            "First Name,Last Name,Company,Job Title,Text,Creation Date,Status\nAnna,Rossi,Vodafone,Manager,Great engineer,01/02/24,VISIBLE\nLuca,Bianchi,X,Y,Hidden one,01/02/24,HIDDEN\n",
        )
        zf.writestr("messages.csv", "FROM,TO,CONTENT\nsecret,secret,private message\n")
        zf.writestr("Connections.csv", "Notes:\nsome notes\n\nFirst Name,Last Name\nA,B\n")


async def test_linkedin_export_reads_only_profile_sections(tmp_path: Path) -> None:
    folder = tmp_path / "linkedin"
    write_export(folder)
    (folder / "Profile.pdf").write_bytes(b"%PDF")
    documents, pdfs = await collect_linkedin(folder)
    assert pdfs == [folder / "Profile.pdf"]
    [doc] = documents
    md = doc.markdown
    assert md.startswith("# LinkedIn profile — Simone Bitti")
    assert "### Senior Software Engineer — Vodafone" in md and "Nov 2021 – Present · Milan" in md
    assert "AI chatbots\nwith LangGraph" in md
    assert "Python, Azure" in md
    assert "Great engineer" in md and "Hidden one" not in md
    assert "private message" not in md and "Via Roma" not in md and "1990" not in md
    assert set(doc.meta["records"]) == {"PROFILE", "POSITIONS", "SKILLS", "RECOMMENDATIONS"}
    assert doc.url == "https://www.linkedin.com/in/simone-bitti"


def test_parse_csv_skips_notes_preamble() -> None:
    assert parse_csv("Notes:\nexport notes\n\nName\nPython\n") == [{"Name": "Python"}]


async def test_linkedin_api_paginates_and_stops_on_no_data() -> None:
    calls: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        domain, start = request.url.params["domain"], request.url.params["start"]
        calls.append((domain, start))
        assert request.headers["LinkedIn-Version"] == "202312"
        if domain == "SKILLS" and start in ("0", "1"):
            links = [{"rel": "next", "href": "..."}] if start == "0" else [{"rel": "next", "href": "..."}]
            return httpx.Response(
                200,
                json={
                    "paging": {"start": int(start), "links": links},
                    "elements": [{"snapshotDomain": "SKILLS", "snapshotData": [{"Name": f"Skill {start}"}]}],
                },
            )
        return httpx.Response(404, json={"message": "No data found for this memberId"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        data = await fetch_snapshot("token", client)
    assert data["SKILLS"] == [{"Name": "Skill 0"}, {"Name": "Skill 1"}]
    assert ("SKILLS", "2") in calls and data["POSITIONS"] == []
    assert not any(domain in {"INBOX", "CONNECTIONS", "PHONE_NUMBERS"} for domain, _ in calls)


async def test_linkedin_api_auth_error() -> None:
    transport = httpx.MockTransport(lambda r: httpx.Response(401))
    async with httpx.AsyncClient(transport=transport) as client:
        with pytest.raises(LinkedInError):
            await fetch_snapshot("expired", client)


def github_handler(request: httpx.Request) -> httpx.Response:
    path = request.url.path
    repo = {
        "name": "AskMyCv",
        "full_name": "me/AskMyCv",
        "owner": {"login": "me"},
        "html_url": "https://github.com/me/AskMyCv",
        "default_branch": "main",
        "stargazers_count": 3,
        "forks_count": 0,
        "pushed_at": "2026-12-01T00:00:00Z",
        "created_at": "2025-05-01T00:00:00Z",
        "topics": ["rag"],
        "language": "Python",
    }
    if path == "/users/me/repos":
        assert request.url.params["type"] == "owner"
        return httpx.Response(
            200,
            json=[
                repo,
                {**repo, "name": "secret", "full_name": "me/secret", "private": True},
                {**repo, "name": "internal", "full_name": "me/internal", "visibility": "internal"},
                {**repo, "name": "forked", "full_name": "me/forked", "fork": True},
                {**repo, "name": "other", "full_name": "org/other", "owner": {"login": "org"}},
            ],
        )
    if path.endswith("/languages"):
        return httpx.Response(200, json={"Python": 800, "TypeScript": 200, "Shell": 1})
    if path.endswith("/readme"):
        return httpx.Response(
            200,
            text="# AskMyCv\n[![badge](https://img.shields.io/x)](https://x)\nGraphRAG assistant.\n<img src='x.png'>",
        )
    if "/git/trees/" in path:
        return httpx.Response(
            200,
            json={
                "tree": [
                    {"path": p, "type": "blob"}
                    for p in [
                        "backend/pyproject.toml",
                        "web/package.json",
                        "infra/main.bicep",
                        ".github/workflows/ci.yml",
                        "node_modules/x/package.json",
                        ".DS_Store",
                    ]
                ]
            },
        )
    if path.endswith("/commits"):
        return httpx.Response(
            200,
            json=[{}],
            headers={
                "link": '<https://api.github.com/x?page=2>; rel="next", <https://api.github.com/x?page=42>; rel="last"'
            },
        )
    if "/contents/" in path:
        name = path.rsplit("/", 1)[-1]
        files = {
            "pyproject.toml": '[project]\ndependencies = ["fastapi>=0.1", "openai"]\n',
            "package.json": json.dumps(
                {"dependencies": {"next": "16"}, "devDependencies": {"typescript": "7"}}
            ),
            "main.bicep": "resource app 'Microsoft.App/containerApps@2025-01-01' = {}",
        }
        return httpx.Response(200, text=files[name])
    return httpx.Response(404)


async def test_github_selects_only_owned_public_repositories() -> None:
    config = GitHubSource(username="me")
    async with httpx.AsyncClient(
        base_url="https://api.github.com", transport=httpx.MockTransport(github_handler)
    ) as client:
        documents = await collect_github(config, token="t", client=client)
    assert [d.title for d in documents] == ["AskMyCv"]
    doc = next(d for d in documents if d.title == "AskMyCv")
    md = doc.markdown
    assert "- Languages: Python 79.9%, TypeScript 20.0%" in md
    assert "Commits by the owner: 42" in md
    assert "fastapi, openai" in md and "next, typescript" in md and "Microsoft.App/containerApps" in md
    assert "ci.yml" in md and "img.shields" not in md and "<img" not in md
    assert "## README" in md and "## AskMyCv" in md  # README headings demoted below the repo title
    assert ".DS_Store" not in md


def test_stack_detection_helpers() -> None:
    paths = [
        "a/b/c/d/package.json",
        "package.json",
        "node_modules/p/package.json",
        "src/App.csproj",
        "requirements-dev.txt",
    ]
    assert pick_manifests(paths) == ["package.json", "requirements-dev.txt", "src/App.csproj"]
    stack = detect_stack(
        {
            "src/App.csproj": '<PackageReference Include="Microsoft.Bot.Builder" /><TargetFramework>net8.0</TargetFramework>'
        },
        [],
    )
    assert stack == {".NET packages": ["Microsoft.Bot.Builder", "net8.0"]}


async def test_documents_connector_reads_docx_and_markdown(tmp_path: Path) -> None:
    from docx import Document

    letters = tmp_path / "lettere"
    letters.mkdir()
    document = Document()
    document.add_heading("Lettera di presentazione", level=1)
    document.add_paragraph("Mi appassiona l'AI generativa.")
    document.add_paragraph("Python", style="List Bullet")
    document.save(letters / "acme.docx")
    (tmp_path / "notes.md").write_text("# Portfolio\nProjects", encoding="utf-8")
    (tmp_path / "~$lock.docx").write_text("x")

    async def no_pdf(path: Path) -> str:
        raise AssertionError("no pdf expected")

    documents = await collect_documents(tmp_path, no_pdf)
    assert [d.id for d in documents] == ["doc:lettere/acme.docx", "doc:notes.md"]
    assert documents[0].kind == "cover_letter"
    assert (
        docx_to_markdown(letters / "acme.docx")
        == "## Lettera di presentazione\nMi appassiona l'AI generativa.\n- Python"
    )
    assert kind_hint("Simone Bitti - cv.pdf") == "cv" and kind_hint("certificato.pdf") == "document"
