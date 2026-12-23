"""Public-domain Spanish books from Project Gutenberg, cleaned, split by book into training and validation."""

import csv
import io
import random
import re
import time
import urllib.request
from pathlib import Path

CATALOG = "https://www.gutenberg.org/cache/epub/feeds/pg_catalog.csv"
BOOK = "https://www.gutenberg.org/cache/epub/{id}/pg{id}.txt"
AGENT = {"User-Agent": "cuentista/0.1 (small research model; github.com/cxnieto/cuentista)"}
START = re.compile(r"\*\*\* ?START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", re.IGNORECASE)
END = re.compile(r"\*\*\* ?END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK", re.IGNORECASE)


def _get(url: str) -> str:
    req = urllib.request.Request(url, headers=AGENT)
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read().decode("utf-8", errors="replace")


def spanish_books() -> list[dict]:
    rows = csv.DictReader(io.StringIO(_get(CATALOG)))
    return [r for r in rows if r.get("Language", "").strip() == "es" and r.get("Type") == "Text"]


def clean(raw: str) -> str:
    """Drop the Gutenberg header and license, transcriber notes and page furniture; keep paragraphs."""
    s = START.search(raw)
    e = END.search(raw)
    text = raw[s.end() if s else 0 : e.start() if e else len(raw)].replace("\r", "")
    text = re.sub(r"\[[^\]]{0,400}\]", "", text)
    text = re.sub(r"[_*]+", "", text)
    paragraphs = [" ".join(p.split()) for p in re.split(r"\n\s*\n", text)]
    keep = [p for p in paragraphs if len(p) > 40 and not p.isupper() and sum(c.isalpha() for c in p) > 0.6 * len(p)]
    return "\n\n".join(keep)


def download(
    out: Path,
    max_chars: int = 60_000_000,
    max_books: int = 400,
    validation: int = 4,
    seed: int = 0,
) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    books = spanish_books()
    random.Random(seed).shuffle(books)
    train, val, used = [], [], []
    total = 0
    for row in books[:max_books]:
        if total >= max_chars:
            break
        try:
            text = clean(_get(BOOK.format(id=row["Text#"])))
        except OSError:
            continue
        if len(text) < 20_000:
            continue
        (val if len(val) < validation else train).append(text)
        used.append(
            {
                "id": row["Text#"],
                "title": row["Title"].replace("\n", " ")[:90],
                "author": row["Authors"][:60],
            }
        )
        total += len(text)
        time.sleep(1.0)
    (out / "train.txt").write_text("\n\n".join(train), encoding="utf-8")
    (out / "val.txt").write_text("\n\n".join(val), encoding="utf-8")
    return {
        "books": used,
        "validation_books": [b["title"] for b in used[:validation]],
        "characters": total,
    }
