# tiny_vision — TinyVLM

A small multimodal causal LM: **an LLM that can see**. One decoder-only trunk
consumes image patches and text tokens as a single causal sequence and predicts
the next text token.

The trunk follows Qwen3-Next: **three Gated DeltaNet layers, then one gated GQA
layer**, repeated five times.

```
gdn | gdn | gdn | gqa   ×5      dim=512, depth=20      91.49M non-embedding params
```

There is no separate vision tower — images are patchified and projected straight
into the token stream (the Fuyu recipe), so the whole 91.5M-parameter trunk is
shared between modalities.

Everything is in **`model.py`**: one `TinyVLMConfig` datamodel, the layers, the
model, generation, and a CLI. The only other file is the test suite.

```
model.py               config + layers + model + generation + CLI
tests/test_model.py    20 checks
```

## Usage

```python
import torch
from model import build_model, build_inputs, param_report, IMAGE_MARKER

model, tok = build_model()          # downloads the SmolLM2 tokenizer
print(param_report(model))

batch = build_inputs(tok, model.cfg, f"{IMAGE_MARKER}What is in this image?",
                     images=torch.randn(1, 3, 224, 224))

out  = model(**batch, labels=batch["input_ids"])   # out["loss"], out["logits"]
text = tok.decode(model.generate(**batch, max_new_tokens=32)[0])
```

```bash
python model.py --help          # param report + train step + generation
python tests/test_model.py      # or: pytest tests/
```

`model.set_grad_checkpointing(True)` is recommended for training — batch 4 at
224px trains in 1.1 GiB.

## Training

```bash
python train.py --stage text     --steps 100 --save text.pt   # language first
python train.py --stage align    --steps 100 --init-from text.pt --save align.pt
python train.py --stage instruct --steps 100 --init-from align.pt --save vlm.pt
```

`text` trains on text only, `align` freezes the trunk and trains just the 1.97M
patch embedding, `instruct` unfreezes everything and trains on image+text. The
default dataset is synthetic (colored squares + their names) so the script runs
with no downloads; replace `SyntheticCaptions` with your own — see
`iter_examples_from_hf` in `train.py`.

**Always build batches with `build_training_batch`, not `labels=input_ids`.** A
224px image is 196 placeholder tokens, so `labels=input_ids` would spend ~98% of
the loss teaching the model to emit `<|image_pad|>`. `build_training_batch` sets
the prompt, the image block and the padding to -100 and supervises only the
target text:

```python
batch = build_training_batch(tok, cfg, f"{IMAGE_MARKER}what color is this?",
                             " red", images=img)
loss = model(**batch)["loss"]
```

`train.py` also handles the details that matter: no weight decay on norms or on
the GDN gate parameters (`A_log`, `dt_bias` set per-head decay rates — decaying
them toward zero drags every head to the same forgetting behaviour), cosine
schedule with warmup, grad clipping, grad accumulation and bf16 autocast.

### Known limitation: one resolution per batch

`build_inputs` / `build_training_batch` take a single stacked `(N, 3, H, W)`
tensor, so all images in a batch share a resolution. `PatchEmbed` and
`build_mrope_positions` both already handle arbitrary per-image grids — only the
batching helpers assume one. Bucket by resolution, or pass images one at a time.

## The config datamodel

`TinyVLMConfig` is the single source of truth for vision, language, trunk and
tokenizer settings. Anything derivable is a read-only property rather than a
stored field, so the dataclass round-trips cleanly.

```python
from model import TinyVLMConfig

cfg = TinyVLMConfig()                       # the 91.49M default
cfg = TinyVLMConfig(depth=12, image_size=336, attn_kv_heads=4)
cfg = TinyVLMConfig.from_tokenizer(tok)     # sizes the vocab, binds special ids

cfg.layer_types      # ('gdn','gdn','gdn','gqa') × 5
cfg.gdn_v_heads      # 16   (8 key heads × 2 value expansion)
cfg.attn_heads       # 8    (with 2 KV heads → 4 queries per KV head)
cfg.rope_dim         # 16   (25% of head_dim, rounded to a multiple of 4)
cfg.sections         # (4, 2, 2)  M-RoPE pairs split across (t, h, w)
cfg.patches_per_image(336)

cfg.save_json("config.json"); TinyVLMConfig.load_json("config.json")
model.save_checkpoint("m.pt");  TinyVLM.load_checkpoint("m.pt")
```

`__post_init__` rejects inconsistent settings up front — a depth that is not a
multiple of `layer_period`, a `dim` not divisible by either head dim, KV heads
that do not divide the query heads, an `image_size` not a multiple of
`patch_size`, an `mrope_section` that does not sum to the available rotary
pairs, or a special-token id outside the vocab.

## Parameter budget

| component | params |
| --- | --- |
| 15 GDN blocks | 73.13M |
| 5 GQA blocks | 18.36M |
| **non-embedding total** | **91.49M** (budget: 100M) |
| text embedding (tied with `lm_head`) | 25.23M |
| patch embedding + projector | 1.97M |
| total | 118.69M |

The patch embedding is counted as an embedding — it is the visual analogue of
`embed_tokens`, mapping raw input into token space rather than doing any mixing.

## Tokenizer

`HuggingFaceTB/SmolLM2-135M` — a modern 49,152-token BPE trained for small
models. At `dim=512` that is 25.2M embedding params (0.28× the trunk), tied
between input and output. Three vision control tokens are added
(`<|vision_start|>`, `<|image_pad|>`, `<|vision_end|>`) and the vocab is padded
to 49,280 (a multiple of 128).

Swap it with `build_model(tokenizer_name=...)`. `Qwen/Qwen3-0.6B` matches the
Qwen3.5 lineage exactly and is better multilingually, but its 151,936-token
vocab costs 77.8M embedding params — 0.85× the entire trunk — a poor trade at
this scale.

> If HF returns a 401, a stale `HF_TOKEN` is in the environment;
> `load_tokenizer` automatically retries anonymously.

## Architecture

### From Qwen3-Next

- **Gated DeltaNet** as the primary mixer, recurrence
  `S_t = a_t S_{t-1}(I − b_t k_t k_tᵀ) + b_t v_t k_tᵀ`, `o_t = S_t q_t`, with
  `a_t = exp(−exp(A_log)·softplus(a + dt_bias))` and `b_t = sigmoid(·)`.
- 2× value-head expansion (8 key heads → 16 value heads, head dim 64),
  L2-normalized q/k, depthwise causal short conv on q/k/v, SiLU-gated output
  RMSNorm.
- **Gated attention** every 4th layer: GQA with 8 query / 2 KV heads, per-head
  QK-RMSNorm, partial RoPE (25% of head dim), sigmoid output gate on `o_proj`.
- Zero-centered RMSNorm everywhere (scale is `1 + w`, `w` initialized to 0),
  pre-norm residual blocks, SwiGLU MLPs, tied input/output embeddings.
- Dense MLPs rather than MoE — at this scale sparsity has nothing to buy.

### Multimodal parts

- **3D M-RoPE** (Qwen2-VL style). Rotary pairs are split across `(t, h, w)`:
  text advances all three axes together, while an image block holds `t` fixed
  and lays its patches out on the `(h, w)` plane, so patch geometry survives
  into the attention scores. Text after an image resumes at `t + max(gh, gw)`.
- Images expand to `<|vision_start|>` + P × `<|image_pad|>` + `<|vision_end|>`;
  the placeholder embeddings are overwritten with projected patch features by a
  masked scatter, which handles batching and interleaving for free.
- Everything is fully causal, image patches included — the Fuyu tradeoff. A
  bidirectional vision tower would read images better; this shares all its
  parameters with the language model instead.

## Inference cost

GDN layers carry an O(1) recurrent state and GQA layers a KV cache, so only 5 of
the 20 layers grow with sequence length. Decoding uses a fast path that skips
the triangular solve entirely and runs the plain recurrence.

`chunk_gated_delta_rule` is the WY / UT-transform form: within a chunk it solves
`(I + T) u = w` for the pseudo-values, then applies them in parallel, so only the
loop over chunks is sequential. Decay enters through an `exp(y_t − y_s)` matrix
rather than being folded into q/k, so every exponent is non-positive and nothing
needs rescaling. `recurrent_gated_delta_rule` is the step-by-step reference.

The tests assert the two agree on outputs, gradients and state-resume to 1e-4;
that prefill + step-by-step decode reproduces a single full forward (with and
without an image in the prefix); that greedy `generate` matches recomputing
argmax from scratch; and that GDN state stays fixed-size while only the KV
caches grow.

The scan runs in fp32 even under autocast, which is why activations dominate
memory. It is pure PyTorch — correct but not fast; swapping in the
`flash-linear-attention` fused kernels is the obvious speedup for real training.
