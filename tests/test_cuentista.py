import os
from pathlib import Path

import numpy as np
import pytest
import torch

from cuentista.data import clean
from cuentista.export import export, reference_logits
from cuentista.model import Config, Cuentista, rotary
from cuentista.tokenizer import train
from cuentista.train import text, unigram_loss

STORY = (
    "Había una vez un niño que vivía cerca del mar. Cada mañana contaba las olas: una, dos, tres.\n\n"
    "El viejo pescador le dijo que el mar guardaba 12 secretos. ¿Cuáles? preguntó el niño.\n\n"
) * 40


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    d = tmp_path_factory.mktemp("m")
    (d / "train.txt").write_text(STORY, encoding="utf-8")
    tok = train([str(d / "train.txt")], vocab=400)
    torch.manual_seed(0)
    model = Cuentista(
        Config(vocab=tok.get_vocab_size(), width=64, layers=2, heads=4, kv_heads=2, hidden=128, context=64)
    )
    return d, tok, model.eval()


def test_clean_drops_gutenberg_header_and_notes():
    raw = (
        "Title\n*** START OF THE PROJECT GUTENBERG EBOOK X ***\n\n[Nota del transcriptor: algo]\n\n"
        "Era una noche oscura y tormentosa en la que nadie salía de su casa.\n\nCAPÍTULO I\n\n"
        "*** END OF THE PROJECT GUTENBERG EBOOK X ***\nlicense"
    )
    assert clean(raw) == "Era una noche oscura y tormentosa en la que nadie salía de su casa."


def test_tokenizer_round_trip_and_digits(tiny):
    _, tok, _ = tiny
    s = "El pescador guardaba 12 secretos."
    assert tok.decode(tok.encode(s).ids) == s
    assert [t for t in tok.encode("12").tokens] == ["1", "2"]


def test_rotary_keeps_length_and_position_zero():
    x = torch.randn(1, 2, 5, 8)
    y = rotary(x, 10000.0)
    assert torch.allclose(y[:, :, 0], x[:, :, 0]) and torch.allclose(y.norm(dim=-1), x.norm(dim=-1), atol=1e-5)


def test_model_is_causal(tiny):
    _, _, model = tiny
    a = torch.tensor([[5, 6, 7, 8]])
    b = torch.tensor([[5, 6, 7, 9]])
    with torch.no_grad():
        assert torch.allclose(model(a)[0, :3], model(b)[0, :3], atol=1e-6)


def test_gguf_export_matches_a_numpy_engine(tiny, tmp_path):
    _, tok, model = tiny
    path = export(model, tok, tmp_path / "m.gguf")
    ids = tok.encode("Había una vez un niño que contaba 3 olas.").ids
    with torch.no_grad():
        ours = model(torch.tensor([ids]))[0].numpy()
    assert np.abs(reference_logits(path, ids) - ours).max() < 1e-4


def test_text_starts_paragraphs_at_end_of_text(tiny):
    _, tok, _ = tiny
    eot = tok.token_to_id("<|endoftext|>")
    assert (
        text(tok, tok.encode("Había una vez").ids + [eot] + tok.encode("El viejo").ids) == "Había una vez\n\nEl viejo"
    )


def test_unigram_floor():
    assert unigram_loss(np.array([0, 0, 1]), np.array([0]), 2) == pytest.approx(-np.log(3 / 5))


@pytest.mark.skipif(not os.environ.get("BARE_LLM"), reason="set BARE_LLM to the bare-llm binary")
def test_bare_llm_agrees(tiny, tmp_path):
    from cuentista.check_bare import compare

    d, tok, model = tiny
    tok.save(str(tmp_path / "tokenizer.json"))
    torch.save({"config": model.c.to_dict(), "state": model.state_dict()}, tmp_path / "cuentista.pt")
    export(model, tok, tmp_path / "cuentista.gguf")
    r = compare(os.environ["BARE_LLM"], Path(tmp_path))
    assert r["same_tokens"] == r["texts"] and r["same_top_token"] == r["positions"]
