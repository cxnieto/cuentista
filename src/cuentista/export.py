"""Write the model as GGUF with the 'llama' architecture and a GPT-2 tokenizer, so llama.cpp, Ollama and
bare-llm can run it."""

import json
from pathlib import Path

import gguf
import numpy as np
from tokenizers import Tokenizer

from .model import Cuentista

NAMES = [
    ("attn_norm.weight", "attn_norm"), ("q.weight", "attn_q"), ("k.weight", "attn_k"), ("v.weight", "attn_v"),
    ("o.weight", "attn_output"), ("ffn_norm.weight", "ffn_norm"), ("gate.weight", "ffn_gate"),
    ("up.weight", "ffn_up"), ("down.weight", "ffn_down"),
]  # fmt: skip


def export(model: Cuentista, tok: Tokenizer, path: str | Path, name: str = "cuentista") -> Path:
    c = model.c
    w = gguf.GGUFWriter(str(path), "llama")
    w.add_name(name)
    w.add_context_length(c.context)
    w.add_embedding_length(c.width)
    w.add_block_count(c.layers)
    w.add_feed_forward_length(c.hidden)
    w.add_head_count(c.heads)
    w.add_head_count_kv(c.kv_heads)
    w.add_layer_norm_rms_eps(c.eps)
    w.add_rope_freq_base(c.rope_base)
    w.add_rope_dimension_count(c.width // c.heads)
    spec = json.loads(tok.to_str())
    vocab = spec["model"]["vocab"]
    tokens = [t for t, _ in sorted(vocab.items(), key=lambda kv: kv[1])]
    merges = [m if isinstance(m, str) else " ".join(m) for m in spec["model"]["merges"]]
    special = {a["content"] for a in spec["added_tokens"] if a.get("special")}
    w.add_tokenizer_model("gpt2")
    w.add_tokenizer_pre("default")
    w.add_token_list(tokens)
    w.add_token_merges(merges)
    w.add_token_types([3 if t in special else 1 for t in tokens])
    eot = vocab["<|endoftext|>"]
    w.add_bos_token_id(eot)
    w.add_eos_token_id(eot)
    w.add_add_bos_token(False)
    sd = {k: v.detach().float().numpy() for k, v in model.state_dict().items()}
    w.add_tensor("token_embd.weight", sd["embed.weight"])
    for i in range(c.layers):
        p = f"blocks.{i}."
        for src, dst in NAMES:
            w.add_tensor(f"blk.{i}.{dst}.weight", np.ascontiguousarray(sd[p + src]))
    w.add_tensor("output_norm.weight", sd["norm.weight"])
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return Path(path)


def reference_logits(path: str | Path, ids: list[int]) -> np.ndarray:
    """Run the GGUF file with plain numpy, token by token with a cache, the way an inference engine does."""
    r = gguf.GGUFReader(str(path))
    t = {x.name: np.asarray(x.data, dtype=np.float32).reshape([int(d) for d in reversed(x.shape)]) for x in r.tensors}

    def field(k):
        f = r.fields[k]
        return f.parts[f.data[0]][0]

    layers, heads, kv = (
        int(field("llama.block_count")),
        int(field("llama.attention.head_count")),
        int(field("llama.attention.head_count_kv")),
    )
    eps, base = (
        float(field("llama.attention.layer_norm_rms_epsilon")),
        float(field("llama.rope.freq_base")),
    )
    emb = t["token_embd.weight"]
    width = emb.shape[1]
    size = width // heads
    freqs = base ** (-np.arange(0, size, 2, dtype=np.float64) / size)

    def norm(x, g):
        return x / np.sqrt((x * x).mean() + eps) * g

    def rope(v, pos):
        v = v.reshape(-1, size // 2, 2)
        c, s = np.cos(pos * freqs), np.sin(pos * freqs)
        a, b = v[..., 0], v[..., 1]
        return np.stack([a * c - b * s, a * s + b * c], -1).reshape(-1, size)

    cache = [([], []) for _ in range(layers)]
    out = []
    for pos, tok in enumerate(ids):
        x = emb[tok].astype(np.float64)
        for i in range(layers):
            p = f"blk.{i}."
            h = norm(x, t[p + "attn_norm.weight"])
            q = rope(t[p + "attn_q.weight"] @ h, pos)
            k = rope(t[p + "attn_k.weight"] @ h, pos)
            v = (t[p + "attn_v.weight"] @ h).reshape(kv, size)
            cache[i][0].append(k)
            cache[i][1].append(v)
            ks, vs = np.stack(cache[i][0]), np.stack(cache[i][1])
            mixed = []
            for head in range(heads):
                g = head // (heads // kv)
                scores = ks[:, g] @ q[head] / np.sqrt(size)
                wts = np.exp(scores - scores.max())
                mixed.append((wts / wts.sum()) @ vs[:, g])
            x = x + t[p + "attn_output.weight"] @ np.concatenate(mixed)
            h = norm(x, t[p + "ffn_norm.weight"])
            gate, up = t[p + "ffn_gate.weight"] @ h, t[p + "ffn_up.weight"] @ h
            x = x + t[p + "ffn_down.weight"] @ (gate / (1 + np.exp(-gate)) * up)
        out.append(emb @ norm(x, t["output_norm.weight"]))
    return np.stack(out)
