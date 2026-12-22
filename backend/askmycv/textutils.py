"""Text helpers: tokenization, BM25, rank fusion, markdown chunking, redaction, name normalization."""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np

# ---------------------------------------------------------------------------
# Tokenization
# ---------------------------------------------------------------------------

_STOPWORDS = frozenset(
    """
    a an and are as at be been but by can could did do does for from had has have he her his how i if in into is it
    its me my no not of on or our she so than that the their them then there these they this to was we were what when
    where which who whom why will with would you your about also any all just more most other some such only own same
    very ever which whose tell know please
    il lo la i gli le un uno una di da in con su per tra fra e ed o od ma se che chi cui non come dove quando quale
    quali quanto quanta quanti quante del dello della dei degli delle al allo alla ai agli alle dal dallo dalla dai
    dagli dalle nel nello nella nei negli nelle sul sullo sulla sui sugli sulle è sono era erano essere ha hanno ho
    hai abbiamo avete aveva avere sua suo suoi sue loro questo questa questi queste quello quella quelli quelle mi ti
    si ci vi ne anche più molto poco tutto tutti tutta tutte già ancora sempre mai dimmi parlami cosa quali qual
    simone bitti
    """.split()
)

_WORD_RE = re.compile(r"[\w#+]+(?:[.\-][\w#+]+)*", re.UNICODE)


def fold(text: str) -> str:
    """Lowercase and strip accents ("Attività" -> "attivita")."""
    decomposed = unicodedata.normalize("NFKD", text.lower())
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def tokenize(text: str) -> list[str]:
    """Search tokens; compound words ("azure-devops", "node.js") also yield their parts."""
    tokens: list[str] = []
    for word in _WORD_RE.findall(fold(text)):
        if word in _STOPWORDS or (len(word) < 2 and word not in {"c", "r"}):
            continue
        tokens.append(word)
        if "-" in word or "." in word:
            tokens.extend(p for p in re.split(r"[.\-]", word) if len(p) > 1 and p not in _STOPWORDS)
    return tokens


# ---------------------------------------------------------------------------
# BM25 and reciprocal rank fusion
# ---------------------------------------------------------------------------


class BM25:
    def __init__(self, documents: list[list[str]], k1: float = 1.4, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.size = len(documents)
        self.lengths = np.array([len(d) for d in documents], dtype=np.float32)
        self.avg_length = float(self.lengths.mean()) if self.size else 0.0
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for index, doc in enumerate(documents):
            for term, freq in Counter(doc).items():
                self.postings[term].append((index, freq))
        self.idf = {
            term: math.log(1 + (self.size - len(p) + 0.5) / (len(p) + 0.5))
            for term, p in self.postings.items()
        }

    def scores(self, query: list[str]) -> np.ndarray:
        scores = np.zeros(self.size, dtype=np.float32)
        if not self.size:
            return scores
        norm = self.k1 * (1 - self.b + self.b * self.lengths / max(self.avg_length, 1e-6))
        for term in set(query):
            for index, freq in self.postings.get(term, ()):
                scores[index] += self.idf[term] * freq * (self.k1 + 1) / (freq + norm[index])
        return scores

    def top(self, query: list[str], k: int) -> list[int]:
        scores = self.scores(query)
        order = np.argsort(-scores)[:k]
        return [int(i) for i in order if scores[i] > 0]


def rrf(rankings: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
    """Reciprocal rank fusion of several ranked id lists."""
    fused: dict[int, float] = defaultdict(float)
    for ranking in rankings:
        for rank, item in enumerate(ranking):
            fused[item] += 1.0 / (k + rank + 1)
    return sorted(fused.items(), key=lambda kv: kv[1], reverse=True)


# ---------------------------------------------------------------------------
# Markdown chunking
# ---------------------------------------------------------------------------


@dataclass
class Section:
    breadcrumb: str
    text: str


_HEADER_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*#*\s*$")


def split_markdown(
    markdown: str, max_chars: int = 1800, overlap: int = 150, merge_below: int = 700
) -> list[Section]:
    """Header-aware chunking: one section per heading, long sections split on paragraphs,
    consecutive tiny sections of the same parent merged so chunks carry enough context."""
    raw: list[Section] = []
    stack: list[tuple[int, str]] = []  # (heading level, title)
    body: list[str] = []
    in_code = False

    def flush() -> None:
        text = "\n".join(body).strip()
        if text and not all(_HEADER_RE.match(line) for line in text.splitlines()):
            raw.append(Section(" > ".join(title for _, title in stack) or "(document)", text))
        body.clear()

    for line in markdown.splitlines():
        if line.strip().startswith("```"):
            in_code = not in_code
        match = None if in_code else _HEADER_RE.match(line)
        if match:
            flush()
            level = len(match.group(1))
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, match.group(2).strip()))
        body.append(line)
    flush()

    merged: list[Section] = []
    for section in raw:
        prev = merged[-1] if merged else None
        same_parent = (
            prev is not None and prev.breadcrumb.split(" > ")[:2] == section.breadcrumb.split(" > ")[:2]
        )
        if prev and same_parent and len(prev.text) + len(section.text) < merge_below:
            prev.text = f"{prev.text}\n\n{section.text}"
        else:
            merged.append(Section(section.breadcrumb, section.text))

    out: list[Section] = []
    for section in merged:
        out.extend(_split_long(section, max_chars, overlap))
    return out


def _split_long(section: Section, max_chars: int, overlap: int) -> list[Section]:
    if len(section.text) <= max_chars:
        return [section]
    paragraphs = [p for p in re.split(r"\n\s*\n", section.text) if p.strip()]
    pieces: list[str] = []
    for paragraph in paragraphs:  # hard-wrap paragraphs that alone exceed the limit
        while len(paragraph) > max_chars:
            cut = paragraph.rfind(" ", 0, max_chars)
            cut = cut if cut > max_chars // 2 else max_chars
            pieces.append(paragraph[:cut])
            paragraph = paragraph[cut:].lstrip()
        pieces.append(paragraph)
    windows: list[str] = []
    current = ""
    for piece in pieces:
        if current and len(current) + len(piece) + 2 > max_chars:
            windows.append(current)
            tail = current[-overlap:]
            tail = tail[tail.find(" ") + 1 :] if " " in tail else tail
            current = tail if len(tail) + len(piece) + 2 <= max_chars else ""
        current = f"{current}\n\n{piece}" if current else piece
    if current:
        windows.append(current)
    return [Section(section.breadcrumb, w.strip()) for w in windows]


# ---------------------------------------------------------------------------
# Privacy
# ---------------------------------------------------------------------------

_PHONE_CANDIDATE = re.compile(r"(?<![\w+])\+?\d[\d\s.\-()]{7,18}\d(?!\w)")
_YEAR_RANGE = re.compile(r"^(19|20)\d{2}\D+(19|20)\d{2}$")
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")


def redact_phone_numbers(text: str) -> str:
    def replace(match: re.Match[str]) -> str:
        value = match.group(0)
        digits = sum(ch.isdigit() for ch in value)
        if not 9 <= digits <= 15 or _YEAR_RANGE.match(value.strip()):
            return value
        return "[phone redacted]"

    return _PHONE_CANDIDATE.sub(replace, text)


def redact_emails(text: str) -> str:
    return _EMAIL.sub("[email redacted]", text)


# ---------------------------------------------------------------------------
# Entity names
# ---------------------------------------------------------------------------

_ALIASES = {
    "k8s": "kubernetes",
    "aks": "azure kubernetes service",
    "golang": "go",
    "postgres": "postgresql",
    "mongo": "mongodb",
    "js": "javascript",
    "ts": "typescript",
    "csharp": "c#",
    "c sharp": "c#",
    "dotnet": ".net",
    "net": ".net",
    "azure openai service": "azure openai",
    "azure open ai": "azure openai",
    "github action": "github actions",
    "ci cd": "ci/cd",
    "cicd": "ci/cd",
    "react.js": "react",
    "reactjs": "react",
    "next.js": "nextjs",
    "node": "node.js",
    "nodejs": "node.js",
    "html5": "html",
    "css3": "css",
}


def normalize_name(name: str) -> str:
    """Canonical key used to merge entity mentions ("K8s" == "Kubernetes", "Next.js" == "NextJS")."""
    key = fold(name).strip()
    key = re.sub(r"[\"'`()\[\]{}]", "", key)
    key = re.sub(r"\s*[-_]\s*", " ", key)
    key = re.sub(r"\s+", " ", key).strip(" .,:;")
    return _ALIASES.get(key, key)
