# cuentista

A small language model that writes stories in Spanish, trained from scratch: my own tokenizer, my own transformer in PyTorch, trained on public-domain Spanish books, exported to GGUF and run by [bare-llm](https://github.com/cxnieto/bare-llm), the C++ engine I wrote. No pretrained weights anywhere.

```
$ bare-llm cuentista.gguf "El viejo pescador miró el mar y" --raw --temp 0.8
El viejo pescador miró el mar y su mirada hacia los campos.
```

The trained model is in the [releases](https://github.com/cxnieto/cuentista/releases): `cuentista.gguf` for bare-llm or llama.cpp, `cuentista.pt` and `tokenizer.json` for PyTorch.

```
pip install -e .
cuentista "Había una vez" --model path/to/release-files
```

## What is inside

| File | What it does |
|---|---|
| `data.py` | Picks Spanish public-domain books from the Project Gutenberg catalog, strips the license and transcriber notes, keeps four books apart for validation |
| `tokenizer.py` | Byte-level BPE, 8,192 tokens, every digit on its own: the split bare-llm expects |
| `model.py` | Llama-style decoder: RMSNorm, rotary positions, grouped attention (6 query heads, 2 key/value heads), SwiGLU. 12.6M parameters |
| `train.py` | AdamW with warmup and cosine decay for a fixed time, validation on the held-out books, samples at the end |
| `export.py` | Writes GGUF with the `llama` architecture and a GPT-2 tokenizer, plus a plain numpy engine that reads the file back |
| `check_bare.py` | Runs the GGUF in bare-llm and compares tokens and predictions with PyTorch |

The whole run is a GitHub Actions workflow (`train.yml`): download, train, export, build bare-llm, compare, publish the release.

## Results

Trained for 150 minutes on a 4-core GitHub Actions runner, on 143 books (60 million characters, 15.8 million tokens). It saw 14.7 million tokens, a bit less than one pass.

| | Perplexity on 4 books it never saw |
|---|---:|
| Knowing only how often each token appears | 1,109 |
| **cuentista** | **75.5** |

Validation loss fell from 5.73 to 4.35 and was still falling when time ran out. A sample with the prompt "Cuando llegó la noche, la niña":

> Cuando llegó la noche, la niña se puso de pie. En el fondo del lecho, un mar azul, silencioso, inmóvil, incesante, invisible, de un cielo, de sus ojos de angustia...

The grammar and the 19th-century style are there. The meaning is not: sentences drift after a few words. That is what 12.6M parameters and 15M tokens of old novels give.

**bare-llm runs it exactly.** On three test texts, bare-llm and PyTorch produce the same tokens and the same most likely next token in 52 of 52 positions, with log-probabilities that differ by at most 0.00001. The export is also checked against an independent numpy engine in the unit tests (difference under 1e-4), and the CI builds bare-llm and repeats the comparison on every push.

## Limits

- Old books, old Spanish: "fué", "á", long sentences. Ask it for a modern story and it writes one from 1890.
- No instruction following and no chat: it continues text.
- The validation books are other books by the same kind of authors, so 75.5 is the perplexity on more Gutenberg fiction, not on Spanish in general.

## Development

```
pip install -e ".[dev]"
ruff check . && ruff format --check . && pytest -q
BARE_LLM=path/to/bare-llm pytest -q     # adds the bare-llm comparison
```

## License

MIT. The books are public domain; Project Gutenberg's license text is stripped before training.
