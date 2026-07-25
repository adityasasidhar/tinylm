"""Correctness checks for model.py. `pytest tests/` or `python tests/test_model.py`."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model import (  # noqa: E402
    HybridCache,
    TinyLM,
    TinyLMConfig,
    build_training_batch,
    chunk_gated_delta_rule,
    load_tokenizer,
    param_report,
    recurrent_gated_delta_rule,
)

# small config so tests stay fast; the real trunk is exercised by the budget test
SMALL = dict(dim=128, depth=4, vocab_size=256, attn_kv_heads=1, eos_token_id=0)


def _tiny_model(**kw):
    torch.manual_seed(0)
    return TinyLM(TinyLMConfig(**{**SMALL, **kw})).eval()


def _gdn_inputs(B=2, H=4, L=37, Dk=16, Dv=16, seed=0):
    torch.manual_seed(seed)
    q = torch.nn.functional.normalize(torch.randn(B, H, L, Dk), dim=-1)
    k = torch.nn.functional.normalize(torch.randn(B, H, L, Dk), dim=-1)
    v = torch.randn(B, H, L, Dv)
    g = -torch.nn.functional.softplus(torch.randn(B, H, L))  # log decay <= 0
    beta = torch.rand(B, H, L)
    return q, k, v, g, beta


# --- the delta rule ---------------------------------------------------------


def test_chunked_matches_recurrent():
    q, k, v, g, beta = _gdn_inputs()
    ref_o, ref_s = recurrent_gated_delta_rule(q, k, v, g, beta)
    for chunk in (1, 8, 16, 64):
        o, s = chunk_gated_delta_rule(q, k, v, g, beta, chunk_size=chunk)
        assert torch.allclose(o, ref_o, atol=1e-4), f"outputs differ (chunk={chunk})"
        assert torch.allclose(s, ref_s, atol=1e-4), f"states differ (chunk={chunk})"


def test_chunked_gradients_match():
    q, k, v, g, beta = _gdn_inputs(L=20, seed=1)
    grads = []
    for fn in (recurrent_gated_delta_rule, chunk_gated_delta_rule):
        ins = [t.clone().requires_grad_(True) for t in (q, k, v, g, beta)]
        fn(*ins)[0].square().mean().backward()
        grads.append([t.grad for t in ins])
    for a, b in zip(*grads):
        assert torch.allclose(a, b, atol=1e-4)


def test_delta_rule_state_resume():
    """Splitting a sequence and carrying the state must equal one long scan."""
    q, k, v, g, beta = _gdn_inputs(L=32, seed=3)
    full, _ = chunk_gated_delta_rule(q, k, v, g, beta, chunk_size=8)
    a, st = chunk_gated_delta_rule(
        *(t[:, :, :12] for t in (q, k, v)), g[:, :, :12], beta[:, :, :12], chunk_size=8
    )
    b, _ = chunk_gated_delta_rule(
        *(t[:, :, 12:] for t in (q, k, v)),
        g[:, :, 12:],
        beta[:, :, 12:],
        chunk_size=8,
        state=st,
    )
    assert torch.allclose(torch.cat([a, b], dim=2), full, atol=1e-4)


# --- causality and cache ----------------------------------------------------


def test_model_is_causal():
    """Changing token t must not move logits at positions < t."""
    model = _tiny_model()
    ids = torch.randint(0, 200, (1, 24))
    base = model(ids)["logits"]
    ids2 = ids.clone()
    ids2[0, 16] = (ids2[0, 16] + 7) % 200
    other = model(ids2)["logits"]
    assert torch.allclose(base[:, :16], other[:, :16], atol=1e-5)
    assert not torch.allclose(base[:, 16:], other[:, 16:], atol=1e-4)


def test_cache_matches_full_forward():
    """Prefill + step-by-step decode must reproduce one full forward pass."""
    model = _tiny_model()
    ids = torch.randint(0, 200, (2, 20))
    full = model(ids)["logits"]

    cache = HybridCache(model.cfg)
    got = [model(ids[:, :12], cache=cache)["logits"]]
    for t in range(12, 20):
        got.append(model(ids[:, t : t + 1], cache=cache)["logits"])
    assert torch.allclose(torch.cat(got, dim=1), full, atol=1e-4)


def test_cache_grows_only_in_attention_layers():
    """GDN state is fixed size; only the 1-in-4 GQA layers grow with length."""
    model = _tiny_model()
    cache = HybridCache(model.cfg)
    model(torch.randint(0, 200, (1, 8)), cache=cache)
    short = cache.memory_bytes()
    gdn_shapes = [c["gdn"].shape for c in cache.layers if "gdn" in c]

    cache2 = HybridCache(model.cfg)
    model(torch.randint(0, 200, (1, 32)), cache=cache2)
    assert [c["gdn"].shape for c in cache2.layers if "gdn" in c] == gdn_shapes
    assert cache2.seq_len == 32 and cache.seq_len == 8
    assert cache2.memory_bytes() > short  # only the KV part grew


def test_greedy_generate_matches_argmax():
    model = _tiny_model()
    ids = torch.randint(0, 200, (1, 10))
    out = model.generate(ids, max_new_tokens=5, temperature=0.0, eos_token_id=-1)
    assert out.shape == (1, 15)
    # each generated token is the argmax of a fresh full forward over the prefix
    cur = ids
    for i in range(5):
        nxt = model(cur)["logits"][:, -1].argmax(-1, keepdim=True)
        assert int(nxt) == int(out[0, 10 + i])
        cur = torch.cat([cur, nxt], dim=1)


def test_rope_positions_continue_across_cache():
    """A cached decode step must get the position it would have had in one pass."""
    model = _tiny_model()
    ids = torch.randint(0, 200, (1, 6))
    cache = HybridCache(model.cfg)
    first = model(ids, cache=cache)
    assert first["positions"][0].tolist() == list(range(6))
    nxt = model(ids[:, :1], cache=cache)
    assert nxt["positions"][0].tolist() == [6]


# --- the config datamodel ---------------------------------------------------


def test_config_derived_properties():
    cfg = TinyLMConfig()
    assert cfg.layer_types == ("gdn", "gdn", "gdn", "gqa") * 5
    assert cfg.n_gdn_layers == 15 and cfg.n_gqa_layers == 5
    assert cfg.gdn_k_heads == 8 and cfg.gdn_v_heads == 16  # 2x value expansion
    assert cfg.attn_heads == 8 and cfg.attn_kv_heads == 2  # 4 queries per KV head
    assert cfg.mlp_hidden == int(512 * 3.5)
    assert 0 < cfg.rope_dim < cfg.attn_head_dim and cfg.rope_dim % 2 == 0


def test_config_json_roundtrip():
    cfg = TinyLMConfig(**SMALL)
    assert TinyLMConfig.from_dict(cfg.to_dict()) == cfg
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "config.json"
        cfg.save_json(p)
        assert TinyLMConfig.load_json(p) == cfg
    # unknown keys are ignored rather than raising
    assert TinyLMConfig.from_dict({**cfg.to_dict(), "not_a_field": 1}) == cfg


def test_config_validation():
    bad = [
        dict(depth=7),  # not a multiple of layer_period
        dict(dim=100),  # not divisible by the head dims
        dict(attn_kv_heads=3),  # does not divide the query heads
        dict(rope_frac=0.001),  # rope_dim collapses below 2
        dict(vocab_size=8, eos_token_id=99),  # eos outside the vocab
        dict(layer_period=1),  # no room for both a GDN and a GQA layer
    ]
    for kw in bad:
        try:
            TinyLMConfig(**{**SMALL, **kw})
        except ValueError:
            continue
        raise AssertionError(f"expected ValueError for {kw}")


def test_checkpoint_roundtrip():
    model = _tiny_model()
    ids = torch.randint(0, 200, (1, 12))
    before = model(ids)["logits"]
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "ckpt.pt"
        model.save_checkpoint(p, step=7)
        loaded = TinyLM.load_checkpoint(p).eval()
        blob = torch.load(p, map_location="cpu", weights_only=False)
    assert loaded.cfg == model.cfg
    assert blob["step"] == 7  # extras ride along for resume
    assert torch.allclose(loaded(ids)["logits"], before, atol=1e-6)


# --- params and training ----------------------------------------------------


def test_layer_pattern_and_budget():
    cfg = TinyLMConfig()
    assert cfg.dim == 512 and cfg.depth == 20
    model = TinyLM(cfg)
    n = model.num_parameters(non_embedding=True)
    assert 91e6 < n <= 100e6, f"{n / 1e6:.2f}M non-embedding params"
    assert model.lm_head.weight is model.embed_tokens.weight  # tied


def test_loss_and_backward():
    model = _tiny_model().train()
    ids = torch.randint(0, 200, (2, 16))
    out = model(ids, labels=ids)
    assert out["loss"].ndim == 0
    out["loss"].backward()
    missing = [n for n, p in model.named_parameters() if p.grad is None]
    assert not missing, f"no gradient for: {missing}"


def test_grad_checkpointing_matches():
    model = _tiny_model().train()
    ids = torch.randint(0, 200, (2, 16))
    grads = []
    for ckpt in (False, True):
        model.zero_grad()
        model.set_grad_checkpointing(ckpt)
        model(ids, labels=ids)["loss"].backward()
        grads.append([p.grad.clone() for p in model.parameters() if p.grad is not None])
    assert len(grads[0]) == len(grads[1]) and grads[0]
    for a, b in zip(*grads):
        assert torch.allclose(a, b, atol=1e-5)


def test_ignore_index_excludes_masked_positions():
    """-100 labels contribute nothing, so masking a span changes the loss."""
    model = _tiny_model()
    ids = torch.randint(0, 200, (1, 16))
    full = model(ids, labels=ids)["loss"]
    masked = ids.clone()
    masked[:, :8] = -100
    part = model(ids, labels=masked)["loss"]
    assert not torch.allclose(full, part)
    assert torch.isfinite(part)


def test_training_batch_pretrain_supervises_everything():
    tok = load_tokenizer()
    cfg = TinyLMConfig.from_tokenizer(tok)
    batch = build_training_batch(tok, cfg, "hello world")
    ids, labels = batch["input_ids"], batch["labels"]
    assert torch.equal(ids, labels)  # every token is a target
    assert int(ids[0, -1]) == cfg.eos_token_id


def test_training_batch_masks_prompt_and_padding():
    tok = load_tokenizer()
    cfg = TinyLMConfig.from_tokenizer(tok)
    batch = build_training_batch(
        tok, cfg, ["Q: hi", "Q: a longer question here"], [" A: yes", " A: no"]
    )
    ids, labels = batch["input_ids"], batch["labels"]
    assert ids.shape == labels.shape and ids.shape[0] == 2
    for row in range(2):
        target = tok([" A: yes", " A: no"][row], add_special_tokens=False)["input_ids"]
        supervised = labels[row][labels[row] != -100]
        assert supervised.tolist() == target + [cfg.eos_token_id]
    # the shorter row is padded and its padding is not supervised
    n_sup = (labels != -100).sum(-1)
    assert bool((labels[0, int(n_sup[0]) + len(tok("Q: hi")["input_ids"]) :] == -100).all())


def test_training_batch_rejects_mismatched_lengths():
    tok = load_tokenizer()
    cfg = TinyLMConfig.from_tokenizer(tok)
    try:
        build_training_batch(tok, cfg, ["a", "b"], [" one"])
    except ValueError as e:
        assert "targets" in str(e)
    else:
        raise AssertionError("expected a ValueError")


def test_tokenizer_sizes_the_vocab():
    tok = load_tokenizer()
    cfg = TinyLMConfig.from_tokenizer(tok)
    assert cfg.vocab_size % 128 == 0 and cfg.vocab_size >= len(tok)
    assert cfg.eos_token_id == tok.eos_token_id
    model = TinyLM(cfg).eval()
    ids = tok("hello world", return_tensors="pt")["input_ids"]
    assert model(ids)["logits"].shape == (1, ids.shape[1], cfg.vocab_size)


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
    print()
    print(param_report(TinyLM(TinyLMConfig())))
