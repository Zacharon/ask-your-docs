"""Load Markdown files and split them into one chunk per heading."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from .errors import AskYourDocsError

HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
FENCE = re.compile(r"^\s*(```|~~~)")
COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
SKIP_FILES = {"README.md"}


@dataclass(frozen=True)
class Chunk:
    """One section of one file. `citation` is the stable id: file#section-slug."""

    file: str
    section: str
    slug: str
    title: str
    body: str

    @property
    def citation(self) -> str:
        return f"{self.file}#{self.slug}"

    @property
    def text(self) -> str:
        """What gets indexed: titles add context that the body may leave implied."""
        return f"{self.title} > {self.section}\n{self.body}"


def slugify(heading: str) -> str:
    """GitHub-style anchor, so a citation also works as a link to the section."""
    slug = heading.strip().lower().replace("`", "")
    slug = re.sub(r"[^\w\s-]", "", slug)
    return re.sub(r"\s", "-", slug)


def chunk_markdown(file: str, markdown: str) -> list[Chunk]:
    """Split on headings, ignoring `#` lines inside code fences.

    Text under the H1 and before the first subheading becomes its own chunk under
    the H1's name. Headings with no body produce no chunk.
    """
    markdown = COMMENT.sub("", markdown)
    title = file
    sections: list[tuple[str, list[str]]] = []
    current: tuple[str, list[str]] | None = None
    in_fence = False

    for line in markdown.splitlines():
        if FENCE.match(line):
            in_fence = not in_fence
        match = None if in_fence else HEADING.match(line)
        if match:
            heading = match.group(2).strip()
            if len(match.group(1)) == 1 and not sections and current is None:
                title = heading
            current = (heading, [])
            sections.append(current)
        elif current is None:
            if line.strip():
                current = (title, [line])
                sections.append(current)
        else:
            current[1].append(line)

    chunks: list[Chunk] = []
    seen: dict[str, int] = {}
    for heading, lines in sections:
        body = "\n".join(lines).strip()
        if not body:
            continue
        slug = slugify(heading)
        seen[slug] = seen.get(slug, 0) + 1
        if seen[slug] > 1:
            slug = f"{slug}-{seen[slug] - 1}"
        chunks.append(Chunk(file=file, section=heading, slug=slug, title=title, body=body))
    return chunks


def load_corpus(root: Path) -> list[Chunk]:
    """Read every Markdown file under `root` in a stable order."""
    if not root.is_dir():
        raise AskYourDocsError(f"corpus folder not found: {root.name}")
    chunks: list[Chunk] = []
    for path in sorted(root.rglob("*.md")):
        if path.name in SKIP_FILES:
            continue
        relative = path.relative_to(root).as_posix()
        chunks.extend(chunk_markdown(relative, path.read_text(encoding="utf-8")))
    if not chunks:
        raise AskYourDocsError(f"no Markdown sections found under {root.name}")
    return chunks


def fingerprint(chunks: list[Chunk], *extra: str) -> str:
    """Hash of the indexed text, used to tell when stored vectors are stale."""
    digest = hashlib.sha256()
    for part in extra:
        digest.update(part.encode("utf-8"))
    for chunk in chunks:
        digest.update(chunk.citation.encode("utf-8"))
        digest.update(chunk.text.encode("utf-8"))
    return digest.hexdigest()[:16]
