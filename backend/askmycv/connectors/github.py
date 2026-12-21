"""GitHub connector: every repository owned by the user, analysed beyond the README.

For each repository it collects metadata, the language breakdown, the README, the
number of commits authored by the owner and the dependency/infra manifests found in
the tree, so the knowledge graph learns the real stack even when a README is thin.
Only public repositories are read, never private ones; forks are skipped unless opted in.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import tomllib
from collections.abc import Callable
from typing import Any
from urllib.parse import quote

import httpx

from ..config import GitHubSource
from . import SourceDocument

log = logging.getLogger(__name__)

API = "https://api.github.com"
HEADERS = {
    "Accept": "application/vnd.github+json",
    "X-GitHub-Api-Version": "2022-11-28",
    "User-Agent": "askmycv-ingest",
}
RAW = {"Accept": "application/vnd.github.raw+json"}

_MANIFESTS = {
    "package.json",
    "pyproject.toml",
    "go.mod",
    "cargo.toml",
    "pom.xml",
    "gemfile",
    "composer.json",
    "package.swift",
    "dockerfile",
    "azure.yaml",
}
_MANIFEST_SUFFIXES = (".csproj", ".fsproj", ".bicep", ".tf")
_SKIP_DIRS = {
    "node_modules",
    "vendor",
    ".venv",
    "venv",
    "dist",
    "build",
    "out",
    ".next",
    "examples",
    "samples",
    "test",
    "tests",
}


async def collect_github(
    config: GitHubSource, token: str = "", client: httpx.AsyncClient | None = None
) -> list[SourceDocument]:
    headers = HEADERS | ({"Authorization": f"Bearer {token}"} if token else {})
    owned = client is None
    client = client or httpx.AsyncClient(base_url=API, headers=headers, timeout=30, follow_redirects=True)
    try:
        repos = await list_repositories(client, config)
        log.info("github: %d repositories selected", len(repos))
        limit = asyncio.Semaphore(4)

        async def analyse(repo: dict[str, Any]) -> SourceDocument | None:
            async with limit:
                try:
                    return await analyse_repository(client, repo, config.username)
                except httpx.HTTPError:
                    log.exception("github: failed to analyse %s", repo.get("full_name"))
                    return None

        documents = await asyncio.gather(*(analyse(r) for r in repos))
        return [d for d in documents if d]
    finally:
        if owned:
            await client.aclose()


async def list_repositories(client: httpx.AsyncClient, config: GitHubSource) -> list[dict[str, Any]]:
    """Public repositories owned by the user. The public listing never returns private ones,
    whatever the token can read, and anything not public is dropped again below."""
    repos: list[dict[str, Any]] = []
    for page in range(1, 20):
        response = await client.get(
            f"/users/{config.username}/repos", params={"type": "owner", "per_page": 100, "page": page}
        )
        response.raise_for_status()
        batch = response.json()
        repos.extend(batch)
        if len(batch) < 100:
            break

    def short(name: str) -> str:
        return name.rsplit("/", 1)[-1].lower()

    excluded = {short(n) for n in config.exclude}
    selected = []
    for repo in repos:
        name = repo["name"].lower()
        if name in excluded or repo["owner"]["login"].lower() != config.username.lower():
            continue
        if repo.get("fork") and not config.include_forks:
            continue
        if repo.get("private") or repo.get("visibility", "public") != "public":
            continue
        selected.append(repo)
    return sorted(selected, key=lambda r: r.get("pushed_at") or "", reverse=True)


async def analyse_repository(
    client: httpx.AsyncClient, repo: dict[str, Any], username: str
) -> SourceDocument:
    full = repo["full_name"]
    branch = repo.get("default_branch") or "main"

    languages_response = await client.get(f"/repos/{full}/languages")
    languages = languages_response.json() if languages_response.status_code == 200 else {}
    readme = clean_readme(await _raw(client, f"/repos/{full}/readme"))
    tree_response = await client.get(f"/repos/{full}/git/trees/{quote(branch)}", params={"recursive": "1"})
    paths = (
        [item["path"] for item in tree_response.json().get("tree", []) if item.get("type") == "blob"]
        if tree_response.status_code == 200
        else []
    )
    files = {
        path: await _raw(client, f"/repos/{full}/contents/{quote(path)}", params={"ref": branch})
        for path in pick_manifests(paths)
    }
    stack = detect_stack(files, paths)
    commits = await commit_count(client, full, username)

    meta = {
        "repo": full,
        "description": repo.get("description"),
        "language": repo.get("language"),
        "languages": _percentages(languages),
        "topics": repo.get("topics") or [],
        "stars": repo.get("stargazers_count", 0),
        "forks": repo.get("forks_count", 0),
        "commits": commits,
        "archived": repo.get("archived", False),
        "fork": repo.get("fork", False),
        "created_at": repo.get("created_at"),
        "pushed_at": repo.get("pushed_at"),
        "homepage": repo.get("homepage") or None,
        "license": (repo.get("license") or {}).get("spdx_id"),
        "stack": stack,
    }
    return SourceDocument(
        id=f"github:{full}",
        kind="github",
        title=repo["name"],
        url=repo.get("html_url"),
        updated_at=(repo.get("pushed_at") or "")[:10] or None,
        markdown=render_repository(repo["name"], repo.get("html_url", ""), meta, paths, readme),
        meta=meta,
    )


async def _raw(client: httpx.AsyncClient, url: str, params: dict[str, str] | None = None) -> str:
    response = await client.get(url, params=params, headers=RAW)
    return response.text if response.status_code == 200 else ""


async def commit_count(client: httpx.AsyncClient, full: str, username: str) -> int | None:
    response = await client.get(f"/repos/{full}/commits", params={"author": username, "per_page": 1})
    if response.status_code != 200:
        return None  # 409: empty repository
    last = re.search(r'[?&]page=(\d+)>;\s*rel="last"', response.headers.get("link", ""))
    return int(last.group(1)) if last else len(response.json())


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def render_repository(name: str, url: str, meta: dict[str, Any], paths: list[str], readme: str) -> str:
    status = "public" + (", archived" if meta["archived"] else "")
    lines = [f"# {name}", "", f"- Repository: {url}", f"- Visibility: {status}"]
    if meta["description"]:
        lines.append(f"- Description: {meta['description']}")
    if meta["languages"]:
        lines.append("- Languages: " + ", ".join(f"{k} {v}%" for k, v in meta["languages"].items()))
    if meta["topics"]:
        lines.append("- Topics: " + ", ".join(meta["topics"]))
    activity = f"- Stars: {meta['stars']} · Forks: {meta['forks']}"
    if meta["commits"] is not None:
        activity += f" · Commits by the owner: {meta['commits']}"
    lines.append(activity)
    lines.append(f"- Created: {(meta['created_at'] or '')[:7]} · Last push: {(meta['pushed_at'] or '')[:7]}")
    if meta["homepage"]:
        lines.append(f"- Homepage: {meta['homepage']}")
    if meta["license"] and meta["license"] != "NOASSERTION":
        lines.append(f"- License: {meta['license']}")
    if meta["stack"]:
        lines += [
            "",
            "## Detected stack",
            *(f"- {label}: {', '.join(items)}" for label, items in meta["stack"].items()),
        ]
    top_level = sorted(
        {
            p.split("/", 1)[0] + ("/" if "/" in p else "")
            for p in paths
            if not p.startswith(".") or p.startswith(".github/")
        }
    )
    if top_level:
        lines += ["", "## Repository layout", ", ".join(top_level[:40])]
    if readme:
        lines += ["", "## README", "", _demote_headings(readme)]
    return "\n".join(lines).strip() + "\n"


def _demote_headings(markdown: str) -> str:
    return re.sub(r"^(#{1,5})(\s)", r"#\1\2", markdown, flags=re.M)


def _percentages(languages: dict[str, int]) -> dict[str, float]:
    total = sum(languages.values()) or 1
    shares = {k: round(100 * v / total, 1) for k, v in sorted(languages.items(), key=lambda kv: -kv[1])}
    return {k: v for k, v in shares.items() if v >= 1}


_BADGE_RE = re.compile(r"\[!\[[^\]]*\]\([^)]*\)\]\([^)]*\)")
_IMAGE_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_HTML_IMG_RE = re.compile(r"<img\b[^>]*>", re.I)
_COMMENT_RE = re.compile(r"<!--.*?-->", re.S)
_TAG_RE = re.compile(
    r"</?(?:p|div|span|br|a|picture|source|h\d|details|summary|sub|sup|center|b|i|em|strong)\b[^>]*>", re.I
)


def clean_readme(markdown: str, limit: int = 20000) -> str:
    """Drop badges, images and layout HTML: noise for the LLM, not meaning."""
    for pattern in (_BADGE_RE, _IMAGE_RE, _HTML_IMG_RE, _COMMENT_RE, _TAG_RE):
        markdown = pattern.sub("", markdown)
    markdown = re.sub(r"&nbsp;", " ", markdown)
    markdown = re.sub(r"\n{3,}", "\n\n", markdown).strip()
    return markdown[:limit]


# ---------------------------------------------------------------------------
# Stack detection from manifests
# ---------------------------------------------------------------------------


def pick_manifests(paths: list[str], limit: int = 10) -> list[str]:
    picked = []
    for path in paths:
        parts = path.lower().split("/")
        name = parts[-1]
        if len(parts) > 4 or any(p in _SKIP_DIRS for p in parts[:-1]):
            continue
        is_requirements = name.startswith("requirements") and name.endswith(".txt")
        if name in _MANIFESTS or name.endswith(_MANIFEST_SUFFIXES) or is_requirements:
            picked.append(path)
    return sorted(picked, key=lambda p: (p.count("/"), p))[:limit]


def detect_stack(files: dict[str, str], paths: list[str]) -> dict[str, list[str]]:
    """Deterministic stack facts: dependency names, Azure resource types, images, CI workflows."""
    found: dict[str, set[str]] = {}

    def add(label: str, items: list[str]) -> None:
        if items:
            found.setdefault(label, set()).update(i.strip() for i in items if i.strip())

    for path, text in files.items():
        name = path.rsplit("/", 1)[-1].lower()
        parser = _PARSERS.get(name)
        if parser is None:
            if name.startswith("requirements"):
                parser = _PARSERS["requirements.txt"]
            elif name.endswith((".csproj", ".fsproj")):
                parser = _PARSERS[".csproj"]
            elif name.endswith(".bicep"):
                parser = _PARSERS[".bicep"]
            elif name.endswith(".tf"):
                parser = _PARSERS[".tf"]
        if parser is None:
            continue
        label, parse = parser
        try:
            add(label, parse(text))
        except (ValueError, KeyError, TypeError, tomllib.TOMLDecodeError):
            log.debug("github: could not parse %s", path)

    workflows = [p.rsplit("/", 1)[-1] for p in paths if p.startswith(".github/workflows/")]
    add("GitHub Actions workflows", workflows)
    if any(p.lower() in {"azure-pipelines.yml", "azure_pipelines.yml"} for p in paths):
        add("CI/CD", ["Azure Pipelines"])
    if any(p.startswith(("manifests/", "k8s/", "charts/")) for p in paths):
        add("CI/CD", ["Kubernetes manifests"])
    return {label: sorted(items, key=str.lower)[:40] for label, items in sorted(found.items())}


def _requirement_name(spec: str) -> str:
    match = re.match(r"\s*([A-Za-z0-9][A-Za-z0-9._\-]*)", spec)
    return match.group(1) if match else ""


def _requirements(text: str) -> list[str]:
    lines = (line.split("#", 1)[0].strip() for line in text.splitlines())
    return [_requirement_name(line) for line in lines if line and not line.startswith("-")]


def _pyproject(text: str) -> list[str]:
    data = tomllib.loads(text)
    project = data.get("project", {})
    specs = list(project.get("dependencies", []))
    for group in project.get("optional-dependencies", {}).values():
        specs += group
    for group in data.get("dependency-groups", {}).values():
        specs += [s for s in group if isinstance(s, str)]
    names = [_requirement_name(s) for s in specs]
    names += [k for k in data.get("tool", {}).get("poetry", {}).get("dependencies", {}) if k != "python"]
    return names


def _package_json(text: str) -> list[str]:
    data = json.loads(text)
    return [*data.get("dependencies", {}), *data.get("devDependencies", {})]


_PARSERS: dict[str, tuple[str, Callable[[str], list[str]]]] = {
    "package.json": ("npm packages", _package_json),
    "requirements.txt": ("Python packages", _requirements),
    "pyproject.toml": ("Python packages", _pyproject),
    "go.mod": ("Go modules", lambda t: re.findall(r"^\s*([\w.\-]+\.[\w.\-/]+)\s+v\d", t, re.M)),
    "cargo.toml": ("Rust crates", lambda t: list(tomllib.loads(t).get("dependencies", {}))),
    "pom.xml": ("Maven artifacts", lambda t: re.findall(r"<artifactId>([^<]+)</artifactId>", t)[1:]),
    "gemfile": ("Ruby gems", lambda t: re.findall(r"^\s*gem\s+['\"]([^'\"]+)", t, re.M)),
    "composer.json": ("PHP packages", lambda t: list(json.loads(t).get("require", {}))),
    "package.swift": (
        "Swift packages",
        lambda t: re.findall(r'\.package\(\s*url:\s*"[^"]*/([^/"]+?)(?:\.git)?"', t),
    ),
    "dockerfile": (
        "Container base images",
        lambda t: re.findall(r"^\s*FROM\s+(?:--\S+\s+)*(\S+)", t, re.M | re.I),
    ),
    "azure.yaml": ("Deployment", lambda t: ["Azure Developer CLI (azd)"]),
    ".csproj": (
        ".NET packages",
        lambda t: (
            re.findall(r'<PackageReference\s+Include="([^"]+)"', t)
            + re.findall(r"<TargetFrameworks?>([^<]+)</TargetFrameworks?>", t)
        ),
    ),
    ".bicep": ("Azure resources (Bicep)", lambda t: re.findall(r"resource\s+\w+\s+'([\w.]+/[\w./]+)@", t)),
    ".tf": ("Terraform resources", lambda t: re.findall(r'resource\s+"(\w+)"', t)),
}
