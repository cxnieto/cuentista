"""Train cuentista: tokenizer, model, a time budget, validation on books it never saw, GGUF at the end."""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .export import export
from .model import Config, Cuentista
from .tokenizer import train as train_tokenizer

PROMPTS = [
    "Había una vez",
    "El viejo pescador miró el mar y",
    "Cuando llegó la noche, la niña",
    "—¿Quién anda ahí? —preguntó",
    "En un pueblo pequeño vivía",
]


def encode(tok, path: Path) -> np.ndarray:
    eot = tok.token_to_id("<|endoftext|>")
    ids: list[int] = []
    for enc in tok.encode_batch(path.read_text(encoding="utf-8").split("\n\n")):
        ids.extend(enc.ids)
        ids.append(eot)
    return np.array(ids, dtype=np.uint16)


def text(tok, ids: list[int]) -> str:
    """Decode, starting a new paragraph at every end-of-text token."""
    eot = tok.token_to_id("<|endoftext|>")
    parts, cur = [], []
    for i in ids + [eot]:
        if i == eot:
            parts.append(tok.decode(cur))
            cur = []
        else:
            cur.append(i)
    return "\n\n".join(p for p in parts if p)


def unigram_loss(train: np.ndarray, val: np.ndarray, vocab: int) -> float:
    """Cross-entropy of a model that only knows how often each token appears: the floor to beat."""
    counts = np.bincount(train, minlength=vocab).astype(np.float64) + 1
    return float(-np.log(counts[val] / counts.sum()).mean())


@torch.no_grad()
def evaluate(model: Cuentista, data: np.ndarray, batches: int, batch: int, seed: int = 0) -> float:
    model.eval()
    g = np.random.default_rng(seed)
    t = model.c.context
    losses = []
    for _ in range(batches):
        idx = g.integers(0, len(data) - t - 1, batch)
        x = torch.from_numpy(np.stack([data[i : i + t] for i in idx]).astype(np.int64))
        y = torch.from_numpy(np.stack([data[i + 1 : i + t + 1] for i in idx]).astype(np.int64))
        losses.append(F.cross_entropy(model(x).flatten(0, 1), y.flatten()).item())
    model.train()
    return float(np.mean(losses))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="out")
    p.add_argument("--minutes", type=float, default=150)
    p.add_argument("--vocab", type=int, default=8192)
    p.add_argument("--width", type=int, default=384)
    p.add_argument("--layers", type=int, default=6)
    p.add_argument("--heads", type=int, default=6)
    p.add_argument("--kv-heads", type=int, default=2)
    p.add_argument("--hidden", type=int, default=1024)
    p.add_argument("--context", type=int, default=256)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--eval-every", type=int, default=250)
    a = p.parse_args()
    torch.manual_seed(0)
    data, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tok = train_tokenizer([str(data / "train.txt")], a.vocab)
    tok.save(str(out / "tokenizer.json"))
    train, val = encode(tok, data / "train.txt"), encode(tok, data / "val.txt")
    c = Config(vocab=tok.get_vocab_size(), width=a.width, layers=a.layers, heads=a.heads, kv_heads=a.kv_heads,
               hidden=a.hidden, context=a.context)  # fmt: skip
    model = Cuentista(c)
    params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.1)
    rng = np.random.default_rng(1)
    start, step, log, best = time.time(), 0, [], math.inf
    budget = a.minutes * 60
    while (elapsed := time.time() - start) < budget:
        frac = elapsed / budget
        for group in opt.param_groups:
            group["lr"] = a.lr * min(1.0, step / 200) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * frac)))
        idx = rng.integers(0, len(train) - c.context - 1, a.batch)
        x = torch.from_numpy(np.stack([train[i : i + c.context] for i in idx]).astype(np.int64))
        y = torch.from_numpy(np.stack([train[i + 1 : i + c.context + 1] for i in idx]).astype(np.int64))
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        if step % a.eval_every == 0:
            v = evaluate(model, val, 20, 16)
            log.append(
                {
                    "step": step,
                    "minutes": round(elapsed / 60, 1),
                    "train": round(loss.item(), 3),
                    "val": round(v, 3),
                }
            )
            print(json.dumps(log[-1]), flush=True)
            if v < best:
                best = v
                torch.save(
                    {"config": c.to_dict(), "state": model.state_dict()},
                    out / "cuentista.pt",
                )
    ckpt = torch.load(out / "cuentista.pt") if (out / "cuentista.pt").exists() else None
    if ckpt:
        model.load_state_dict(ckpt["state"])
    model.eval()
    final = evaluate(model, val, 60, 16, seed=7)
    floor = unigram_loss(train, val, c.vocab)
    export(model, tok, out / "cuentista.gguf")
    samples = [tok.decode(model.generate(tok.encode(q).ids, 80, seed=s)) for s, q in enumerate(PROMPTS)]
    metrics = {
        "parameters": params,
        "steps": step,
        "tokens_seen": step * a.batch * c.context,
        "train_tokens": int(len(train)),
        "val_tokens": int(len(val)),
        "val_loss": round(final, 3),
        "val_perplexity": round(math.exp(final), 1),
        "unigram_perplexity": round(math.exp(floor), 1),
        "config": c.to_dict(),
        "log": log,
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1, ensure_ascii=False))
    (out / "samples.txt").write_text("\n\n---\n\n".join(samples), encoding="utf-8")
    print(json.dumps({k: v for k, v in metrics.items() if k != "log"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
