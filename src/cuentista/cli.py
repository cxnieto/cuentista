import argparse
import sys
from pathlib import Path

import torch

from .model import Config, Cuentista
from .tokenizer import load
from .train import text


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="cuentista", description="Write the start of a story in Spanish.")
    p.add_argument("prompt", nargs="?", default="Había una vez")
    p.add_argument("--model", default="out", help="folder with cuentista.pt and tokenizer.json")
    p.add_argument("-n", type=int, default=120, help="tokens to write")
    p.add_argument("--temp", type=float, default=0.8)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    folder = Path(a.model)
    if not (folder / "cuentista.pt").exists():
        print(
            f"error: no model in {folder}. Download it from the repository's releases.",
            file=sys.stderr,
        )
        return 2
    ckpt = torch.load(folder / "cuentista.pt", map_location="cpu")
    model = Cuentista(Config(**ckpt["config"]))
    model.load_state_dict(ckpt["state"])
    model.eval()
    tok = load(folder / "tokenizer.json")
    print(text(tok, model.generate(tok.encode(a.prompt).ids, a.n, a.temp, seed=a.seed)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
