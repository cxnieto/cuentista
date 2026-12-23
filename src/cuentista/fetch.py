import argparse
import json
from pathlib import Path

from .data import download


def main() -> None:
    p = argparse.ArgumentParser(description="Download public-domain Spanish books from Project Gutenberg.")
    p.add_argument("--out", default="data")
    p.add_argument("--max-chars", type=int, default=60_000_000)
    a = p.parse_args()
    info = download(Path(a.out), a.max_chars)
    (Path(a.out) / "books.json").write_text(json.dumps(info, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{len(info['books'])} books, {info['characters']:,} characters")


if __name__ == "__main__":
    main()
