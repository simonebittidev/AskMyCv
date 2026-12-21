"""LinkedIn connector.

Three ways in, all normalized to the same records (LinkedIn uses the same field names
in the export CSVs and in the API snapshot):

1. Member Data Portability API (EU/EEA members, LINKEDIN_ACCESS_TOKEN with the
   `r_dma_portability_self_serve` scope): https://api.linkedin.com/rest/memberSnapshotData
2. The official data export ("Get a copy of your data"): the ZIP or its extracted CSVs.
3. The profile PDF ("More > Save to PDF"): returned as a document for vision conversion.

Only profile sections are read (allow-list). Messages, connections, contacts, ads and
any other domain are never requested or opened.
"""

from __future__ import annotations

import csv
import io
import logging
import re
import zipfile
from pathlib import Path
from typing import Any

import httpx

from . import SourceDocument

log = logging.getLogger(__name__)

API_URL = "https://api.linkedin.com/rest/memberSnapshotData"
API_VERSION = "202312"  # the only version this endpoint accepts

# (snapshot domain, export CSV name, section title)
SECTIONS: list[tuple[str, str, str]] = [
    ("PROFILE", "profile", "Profile"),
    ("PROFILE_SUMMARY", "profile summary", "About"),
    ("POSITIONS", "positions", "Experience"),
    ("EDUCATION", "education", "Education"),
    ("SKILLS", "skills", "Skills"),
    ("CERTIFICATIONS", "certifications", "Licenses & certifications"),
    ("LANGUAGES", "languages", "Languages"),
    ("PROJECTS", "projects", "Projects"),
    ("HONORS", "honors", "Honors & awards"),
    ("COURSES", "courses", "Courses"),
    ("PUBLICATIONS", "publications", "Publications"),
    ("PATENTS", "patents", "Patents"),
    ("VOLUNTEERING_EXPERIENCES", "volunteering", "Volunteering"),
    ("ORGANIZATIONS", "organizations", "Organizations"),
    ("TEST_SCORES", "test scores", "Test scores"),
    ("CAUSES_YOU_CARE_ABOUT", "causes you care about", "Causes"),
    ("RECOMMENDATIONS", "recommendations_received", "Recommendations"),
]
_BY_DOMAIN = {domain: title for domain, _, title in SECTIONS}
_BY_CSV = {name: domain for domain, name, _ in SECTIONS}

# Personal fields never ingested even inside allowed sections.
_BLOCKED = {
    "address",
    "birth date",
    "zip code",
    "maiden name",
    "instant messengers",
    "twitter handles",
    "phone numbers",
    "email address",
    "email addresses",
    "license number",
}


class LinkedInError(RuntimeError):
    pass


async def collect_linkedin(
    folder: Path, token: str = "", client: httpx.AsyncClient | None = None
) -> tuple[list[SourceDocument], list[Path]]:
    """Returns the structured profile document (if any data was found) and profile PDFs to convert."""
    records: dict[str, list[dict[str, str]]] = {}
    if folder.exists():
        records.update(read_export(folder))
    if token:
        records.update(await fetch_snapshot(token, client))  # API data wins over an older export
    pdfs = sorted(folder.glob("*.pdf")) if folder.exists() else []
    records = {domain: rows for domain, rows in records.items() if rows}
    if not records:
        return [], pdfs
    document = SourceDocument(
        id="linkedin:profile",
        kind="linkedin",
        title="LinkedIn profile",
        url=_profile_url(records),
        markdown=render_profile(records),
        meta={"records": records},
    )
    return [document], pdfs


# ---------------------------------------------------------------------------
# Member Data Portability API
# ---------------------------------------------------------------------------


async def fetch_snapshot(
    token: str, client: httpx.AsyncClient | None = None
) -> dict[str, list[dict[str, str]]]:
    owned = client is None
    client = client or httpx.AsyncClient(timeout=30)
    headers = {"Authorization": f"Bearer {token}", "LinkedIn-Version": API_VERSION}
    out: dict[str, list[dict[str, str]]] = {}
    try:
        for domain in _BY_DOMAIN:
            rows: list[dict[str, str]] = []
            for start in range(0, 50):
                response = await client.get(
                    API_URL, params={"q": "criteria", "domain": domain, "start": start}, headers=headers
                )
                if response.status_code in (401, 403):
                    raise LinkedInError(
                        f"LinkedIn API returned {response.status_code}: the token is expired or lacks the "
                        "Member Data Portability (Member) product (EU/EEA members only)."
                    )
                if response.status_code >= 400:
                    if "no data found" not in response.text.lower():
                        log.warning("linkedin: %s page %d -> HTTP %d", domain, start, response.status_code)
                    break  # LinkedIn signals the end of a domain with an error
                payload = response.json()
                for element in payload.get("elements", []):
                    rows.extend(_clean(r) for r in element.get("snapshotData") or [])
                links = payload.get("paging", {}).get("links", [])
                if not any(link.get("rel") == "next" for link in links):
                    break
            out[domain] = rows
            log.info("linkedin api: %s -> %d records", domain, len(rows))
    finally:
        if owned:
            await client.aclose()
    return out


# ---------------------------------------------------------------------------
# Data export (ZIP or CSV files)
# ---------------------------------------------------------------------------


def read_export(folder: Path) -> dict[str, list[dict[str, str]]]:
    out: dict[str, list[dict[str, str]]] = {}
    for archive in sorted(folder.glob("*.zip")):
        with zipfile.ZipFile(archive) as zf:
            for member in zf.namelist():
                domain = _domain_for(member)
                if domain:
                    out[domain] = parse_csv(zf.read(member).decode("utf-8-sig", errors="replace"))
    for path in sorted(folder.rglob("*.csv")):
        domain = _domain_for(path.name)
        if domain:
            out[domain] = parse_csv(path.read_text(encoding="utf-8-sig", errors="replace"))
    return out


def _domain_for(filename: str) -> str | None:
    name = filename.rsplit("/", 1)[-1].lower()
    return _BY_CSV.get(name[:-4]) if name.endswith(".csv") else None


def parse_csv(text: str) -> list[dict[str, str]]:
    lines = text.splitlines()
    if lines and lines[0].lower().startswith("notes:"):  # some exports start with a notes paragraph
        blank = next((i for i, line in enumerate(lines) if not line.strip()), 0)
        lines = lines[blank + 1 :]
    reader = csv.DictReader(io.StringIO("\n".join(lines)))
    return [_clean(row) for row in reader]


def _clean(row: dict[str, Any]) -> dict[str, str]:
    return {
        str(k).strip(): str(v).strip()
        for k, v in row.items()
        if k and v not in (None, "") and str(k).strip().lower() not in _BLOCKED
    }


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


_PROFILE_URL = re.compile(r"https?://[\w.]*linkedin\.com/in/[^\s\],;]+")


def _profile_url(records: dict[str, list[dict[str, str]]]) -> str | None:
    for row in records.get("PROFILE", []):
        match = _PROFILE_URL.search(row.get("Websites", ""))
        if match:
            return match.group(0)
    return None


def _period(row: dict[str, str], start: str = "Started On", end: str = "Finished On") -> str:
    begin, finish = row.get(start, ""), row.get(end, "")
    if not begin and not finish:
        return ""
    return f"{begin or '?'} – {finish or 'Present'}"


def render_profile(records: dict[str, list[dict[str, str]]]) -> str:
    lines = ["# LinkedIn profile"]
    for row in records.get("PROFILE", []):
        name = " ".join(filter(None, [row.get("First Name"), row.get("Last Name")]))
        if name:
            lines[0] = f"# LinkedIn profile — {name}"
        for key in ("Headline", "Industry", "Geo Location", "Websites"):
            if row.get(key):
                lines.append(f"- {key}: {row[key]}")
        if row.get("Summary"):
            lines += ["", "## About", "", row["Summary"]]
    for row in records.get("PROFILE_SUMMARY", []):
        lines += ["", "## About", "", *row.values()]

    for domain, _, title in SECTIONS[2:]:
        rows = records.get(domain, [])
        if not rows:
            continue
        lines += ["", f"## {title}", ""]
        if domain == "POSITIONS":
            for row in rows:
                lines += [f"### {row.get('Title', 'Role')} — {row.get('Company Name', '')}".rstrip(" —")]
                meta = " · ".join(filter(None, [_period(row), row.get("Location")]))
                lines += [meta] if meta else []
                lines += ["", row["Description"]] if row.get("Description") else []
                lines.append("")
        elif domain == "EDUCATION":
            for row in rows:
                lines.append(f"### {row.get('School Name', 'School')}")
                details = [
                    row.get("Degree Name"),
                    _period(row, "Start Date", "End Date"),
                    row.get("Notes"),
                    row.get("Activities"),
                ]
                lines += [d for d in details if d] + [""]
        elif domain == "SKILLS":
            lines.append(", ".join(r.get("Name", "") for r in rows if r.get("Name")))
        elif domain == "LANGUAGES":
            lines += [
                f"- {r.get('Name', '')}" + (f" ({r['Proficiency']})" if r.get("Proficiency") else "")
                for r in rows
            ]
        elif domain == "RECOMMENDATIONS":
            for row in rows:
                if row.get("Status", "VISIBLE").upper() != "VISIBLE" or not row.get("Text"):
                    continue
                author = " ".join(filter(None, [row.get("First Name"), row.get("Last Name")]))
                role = " @ ".join(filter(None, [row.get("Job Title"), row.get("Company")]))
                lines += [
                    f"> {row['Text']}",
                    f"— {author}{', ' + role if role else ''} ({row.get('Creation Date', '')})",
                    "",
                ]
        else:
            for row in rows:
                lines.append("- " + "; ".join(f"{k}: {v}" for k, v in row.items()))
    return "\n".join(lines).strip() + "\n"
