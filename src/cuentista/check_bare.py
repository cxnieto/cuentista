"""Run the exported GGUF in bare-llm (my C++ engine) and compare its tokens and predictions with PyTorch."""

import argparse
import json
import subprocess
from pathlib import Path

import torch

from .model import Config, Cuentista
from .tokenizer import load

TEXTS = [
    "Había una vez un hombre que vivía solo en una casa junto al río.",
    "—¿Quién anda ahí? —preguntó la niña, y nadie le respondió.",
    "En 1885 llegaron al pueblo tres forasteros con 12 mulas cargadas de sal.",
]


def compare(binary: str, folder: Path) -> dict:
    ckpt = torch.load(folder / "cuentista.pt", map_location="cpu")
    model = Cuentista(Config(**ckpt["config"]))
    model.load_state_dict(ckpt["state"])
    model.eval()
    tok = load(folder / "tokenizer.json")
    gguf = str(folder / "cuentista.gguf")
    same_tokens = positions = same_top = 0
    worst = 0.0
    for t in TEXTS:
        ids = tok.encode(t).ids
        theirs = [
            int(x)
            for x in subprocess.run(
                [binary, gguf, "--tokens", t],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.split()
        ]
        same_tokens += theirs == ids
        rows = subprocess.run([binary, gguf, "--score", t], capture_output=True, text=True, check=True).stdout.split(
            "\n"
        )
        with torch.no_grad():
            logp = model(torch.tensor([ids]))[0].log_softmax(-1)
        for i, row in enumerate(r for r in rows if r.strip()):
            best, lp = row.split()
            if i + 1 >= len(ids):
                break
            positions += 1
            same_top += int(best) == int(logp[i].argmax())
            worst = max(worst, abs(float(lp) - float(logp[i, ids[i + 1]])))
    return {"texts": len(TEXTS), "same_tokens": same_tokens, "positions": positions, "same_top_token": same_top,
            "max_logprob_difference": round(worst, 5)}  # fmt: skip


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("binary")
    p.add_argument("--model", default="out")
    a = p.parse_args()
    print(json.dumps(compare(a.binary, Path(a.model))))


if __name__ == "__main__":
    main()
