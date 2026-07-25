"""Pretrain TinyLM on TinyStories.

    python train.py prepare --max-docs 300000        # tokenize -> data/*.bin
    python train.py train   --steps 6000 --save runs/tiny.pt
    python train.py sample  --load runs/tiny.pt --prompt "Once upon a time"


Tokens are packed end-to-end into one flat uint16 array and sampled as random
fixed-length windows, so every token is trained on and nothing is wasted on
padding.  Documents are separated by EOS; a window may straddle a boundary,
which is normal for pretraining and teaches the model to start fresh after EOS.

Mixed precision is chosen from the hardware: bf16 where supported (Ampere and
newer), otherwise fp16 with a gradient scaler -- Kaggle's P100 (sm_60) and T4
(sm_75) have no bf16, so `--amp auto` matters there.

Checkpoints carry optimizer state and the step counter, so a run cut off by a
session limit resumes exactly where it stopped:

    python train.py train --resume runs/tiny.pt --steps 6000

Two GPUs (Kaggle's T4 x2) via torchrun -- each rank holds a full replica and
takes its own slice of the batch:

    torchrun --standalone --nproc_per_node=2 train.py train --steps 6000
"""

from __future__ import annotations

import argparse
import contextlib
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from model import TinyLM, TinyLMConfig, build_model, load_tokenizer, param_report

ON_KAGGLE = Path("/kaggle/working").exists()
DATA_DIR = Path("/kaggle/working/data") if ON_KAGGLE else Path("data")
DEFAULT_SAVE = "/kaggle/working/tiny.pt" if ON_KAGGLE else "runs/tiny.pt"

TINYSTORIES_REPO = "skeskinen/TinyStories-hf"
SHARDS = {
    "train": "data/train-00000-of-00004-2d5a1467fff1081b.parquet",
    "val": "data/validation-00000-of-00001-869c898b519ad725.parquet",
}
DEFAULT_TOKENIZER = "HuggingFaceTB/SmolLM2-135M"


# ---------------------------------------------------------------------------
# Precision
# ---------------------------------------------------------------------------


def setup_distributed() -> tuple[int, int, int, bool]:
    """Join a torchrun process group if one exists. Returns (rank, local, world, ddp)."""
    if "RANK" not in os.environ or int(os.environ.get("WORLD_SIZE", 1)) == 1:
        return 0, 0, 1, False
    cuda = torch.cuda.is_available()
    dist.init_process_group("nccl" if cuda else "gloo")
    rank = int(os.environ["RANK"])
    local = int(os.environ["LOCAL_RANK"])
    if cuda:
        torch.cuda.set_device(local)
    return rank, local, int(os.environ["WORLD_SIZE"]), True


def resolve_amp(device: torch.device, choice: str):
    """Pick a mixed-precision mode. Returns (dtype|None, autocast, scaler).

    bf16 needs no loss scaling; fp16 does, or small gradients flush to zero.
    The GDN scan always runs in fp32 internally regardless, so only the matmuls
    and projections are affected here.
    """
    if device.type != "cuda" or choice == "off":
        return None, contextlib.nullcontext(), None
    if choice == "auto":
        choice = "bf16" if torch.cuda.is_bf16_supported() else "fp16"
    if choice == "bf16":
        return torch.bfloat16, torch.autocast("cuda", dtype=torch.bfloat16), None
    return (
        torch.float16,
        torch.autocast("cuda", dtype=torch.float16),
        torch.amp.GradScaler("cuda"),
    )


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------


def prepare(args) -> None:
    """Tokenize TinyStories into flat uint16 token arrays."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    tok = load_tokenizer(args.tokenizer)
    if len(tok) > 65536:
        raise ValueError("vocab exceeds uint16; widen the dtype in prepare/load_tokens")
    eos = tok.eos_token_id

    for split, remote in SHARDS.items():
        out = DATA_DIR / f"{split}.bin"
        if out.exists() and not args.overwrite:
            print(f"{split}: {out} exists, skipping (use --overwrite to redo)")
            continue
        path = hf_hub_download(TINYSTORIES_REPO, remote, repo_type="dataset")
        texts = pq.read_table(path, columns=["text"]).column("text").to_pylist()
        limit = args.max_docs if split == "train" else max(1, args.max_docs // 50)
        texts = texts[:limit]

        chunks, total = [], 0
        t0 = time.perf_counter()
        for i in range(0, len(texts), 1000):
            batch = tok(texts[i : i + 1000], add_special_tokens=False)["input_ids"]
            for ids in batch:
                chunks.append(np.asarray(ids + [eos], dtype=np.uint16))
                total += len(ids) + 1
            if i and i % 50000 == 0:
                print(f"  {split}: {i}/{len(texts)} docs, {total / 1e6:.1f}M tokens")
        arr = np.concatenate(chunks)
        arr.tofile(out)
        print(
            f"{split}: {len(texts)} docs -> {len(arr) / 1e6:.2f}M tokens "
            f"({out.stat().st_size / 1e6:.0f} MB) in {time.perf_counter() - t0:.0f}s"
        )


def load_tokens(split: str) -> np.ndarray:
    path = DATA_DIR / f"{split}.bin"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing -- run `python train.py prepare` first")
    return np.memmap(path, dtype=np.uint16, mode="r")


def get_batch(tokens, batch_size, seq_len, device, rng):
    """Random windows. Inputs and labels are the same slice -- `forward` shifts."""
    ix = rng.integers(0, len(tokens) - seq_len - 1, size=batch_size)
    x = np.stack([tokens[i : i + seq_len].astype(np.int64) for i in ix])
    ids = torch.from_numpy(x)
    if str(device).startswith("cuda"):
        ids = ids.pin_memory().to(device, non_blocking=True)
    else:
        ids = ids.to(device)
    return ids, ids


# ---------------------------------------------------------------------------
# Optimizer
# ---------------------------------------------------------------------------


def param_groups(model: TinyLM, weight_decay: float) -> list[dict]:
    """No weight decay on norms, biases, or the GDN gate parameters.

    `A_log` and `dt_bias` parameterize per-head decay rates; decaying them
    toward zero would drag every head to the same forgetting behaviour.
    """
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        skip = p.ndim < 2 or name.endswith(("A_log", "dt_bias")) or "norm" in name
        (no_decay if skip else decay).append(p)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


def lr_at(step, total, base, warmup, min_ratio=0.1):
    if step < warmup:
        return base * (step + 1) / max(1, warmup)
    t = min(1.0, (step - warmup) / max(1, total - warmup))
    return base * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * t)))


@torch.no_grad()
def evaluate(model, tokens, batch_size, seq_len, device, iters, autocast) -> float:
    model.eval()
    rng = np.random.default_rng(1234)  # fixed windows, so eval is comparable
    losses = []
    for _ in range(iters):
        ids, labels = get_batch(tokens, batch_size, seq_len, device, rng)
        with autocast:
            losses.append(model(ids, labels=labels)["loss"].item())
    model.train()
    return float(np.mean(losses))


# ---------------------------------------------------------------------------
# Train
# ---------------------------------------------------------------------------


def train(args) -> None:
    rank, local_rank, world, ddp = setup_distributed()
    master = rank == 0
    device = torch.device(
        f"cuda:{local_rank}" if ddp and torch.cuda.is_available() else args.device
    )
    log = print if master else (lambda *a, **k: None)

    torch.manual_seed(args.seed + rank)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    train_tokens, val_tokens = load_tokens("train"), load_tokens("val")
    log(
        f"data: {len(train_tokens) / 1e6:.2f}M train / "
        f"{len(val_tokens) / 1e6:.2f}M val tokens"
    )

    # ---- model, optimizer, and any prior training state ----
    start_step, best = 0, float("inf")
    resume_blob = None
    if args.resume and Path(args.resume).exists():
        resume_blob = torch.load(args.resume, map_location="cpu", weights_only=False)
        model = TinyLM(TinyLMConfig.from_dict(resume_blob["config"]))
        model.load_state_dict(resume_blob["state_dict"])
        tok = load_tokenizer(model.cfg.tokenizer_name)
        start_step = resume_blob.get("step", 0) + 1
        best = resume_blob.get("best_val", float("inf"))
        log(f"resumed {args.resume} at step {start_step} (best val {best:.3f})")
    else:
        overrides = {
            k: v
            for k, v in (
                ("dim", args.dim),
                ("depth", args.depth),
                ("gdn_chunk_size", args.chunk_size),
                ("max_seq_len", args.seq_len),
            )
            if v is not None
        }
        model, tok = build_model(tokenizer_name=args.tokenizer, **overrides)
    model = model.to(device)
    model.set_grad_checkpointing(not args.no_checkpointing)
    log(param_report(model))

    raw_model = model
    if ddp:
        # Non-reentrant checkpointing (use_reentrant=False in the model) is
        # DDP-safe on its own, so no static_graph -- which would be mutually
        # exclusive with the no_sync() used for gradient accumulation below.
        model = DistributedDataParallel(
            model, device_ids=[local_rank] if device.type == "cuda" else None
        )

    opt = torch.optim.AdamW(
        param_groups(raw_model, args.weight_decay),
        lr=args.lr,
        betas=(0.9, 0.95),
        eps=1e-8,
        fused=device.type == "cuda",
    )
    dtype, autocast, scaler = resolve_amp(device, args.amp)
    if resume_blob is not None:
        if "optimizer" in resume_blob:
            opt.load_state_dict(resume_blob["optimizer"])
        if scaler is not None and resume_blob.get("scaler"):
            scaler.load_state_dict(resume_blob["scaler"])
        del resume_blob

    gpu = torch.cuda.get_device_name(local_rank) if device.type == "cuda" else "cpu"
    prec = "fp32" if dtype is None else str(dtype).split(".")[-1]
    tokens_per_step = args.batch_size * args.seq_len * args.grad_accum * world
    log(
        f"\n{world}x {gpu} | precision {prec}"
        f"{' + grad scaler' if scaler is not None else ''}\n"
        f"{args.steps} steps x {tokens_per_step} tokens = "
        f"{args.steps * tokens_per_step / 1e6:.1f}M tokens total"
        + (f"  ({args.batch_size} seqs/GPU x {world} GPUs)" if ddp else "")
    )

    # each rank draws different windows; eval uses a fixed seed so ranks agree
    rng = np.random.default_rng(args.seed + start_step + 1000 * rank)
    deadline = t0 = time.perf_counter()
    deadline += args.max_minutes * 60 if args.max_minutes else float("inf")

    def checkpoint(step, val_loss):
        if not args.save or not master:
            return
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        raw_model.save_checkpoint(
            args.save,
            step=step,
            best_val=min(best, val_loss),
            optimizer=opt.state_dict(),
            scaler=scaler.state_dict() if scaler is not None else None,
        )

    model.train()
    running, stopped = None, False
    for step in range(start_step, args.steps):
        lr = lr_at(step, args.steps, args.lr, args.warmup)
        for group in opt.param_groups:
            group["lr"] = lr

        for micro in range(args.grad_accum):
            ids, labels = get_batch(
                train_tokens, args.batch_size, args.seq_len, device, rng
            )
            # skip the all-reduce on every micro-step but the last
            sync = (not ddp) or micro == args.grad_accum - 1
            with contextlib.nullcontext() if sync else model.no_sync():
                with autocast:
                    loss = model(ids, labels=labels)["loss"]
                scaled = loss / args.grad_accum
                scaler.scale(scaled).backward() if scaler else scaled.backward()

        if scaler:
            scaler.unscale_(opt)
        gnorm = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), args.clip)
        if scaler:
            scaler.step(opt)
            scaler.update()
        else:
            opt.step()
        opt.zero_grad(set_to_none=True)

        lv = loss.item()
        running = lv if running is None else 0.9 * running + 0.1 * lv
        if step % args.log_every == 0 or step == args.steps - 1:
            elapsed = time.perf_counter() - t0
            done = step - start_step + 1
            seen = done * tokens_per_step
            log(
                f"step {step:>6}/{args.steps}  loss {running:6.3f}  "
                f"ppl {math.exp(min(running, 20)):8.1f}  lr {lr:.2e}  "
                f"|g| {gnorm:5.2f}  {seen / 1e6:6.1f}M tok  "
                f"{seen / elapsed:6.0f} tok/s"
            )

        if args.eval_every and (step + 1) % args.eval_every == 0:
            # every rank evaluates the same fixed windows, so they stay in step
            vl = evaluate(
                raw_model, val_tokens, args.batch_size, args.seq_len,
                device, args.eval_iters, autocast,
            )
            flag = ""
            if vl < best:
                checkpoint(step, vl)
                best, flag = vl, " *saved"
            log(f"  eval  val loss {vl:.3f}  ppl {math.exp(min(vl, 20)):.1f}{flag}")
            if args.sample_every_eval and master:
                show_sample(raw_model, tok, device, autocast)

        # rank 0 owns the clock; broadcast so every rank breaks on the same step
        out_of_time = torch.tensor(
            int(time.perf_counter() > deadline), device=device
        )
        if ddp:
            dist.broadcast(out_of_time, src=0)
        if bool(out_of_time):
            log(f"\nhit --max-minutes {args.max_minutes}, stopping at step {step}")
            checkpoint(step, best)
            stopped = True
            break

    dt = time.perf_counter() - t0
    done = (step if stopped else args.steps - 1) - start_step + 1
    log(
        f"\n{done} steps in {dt / 60:.1f} min, "
        f"{done * tokens_per_step / 1e6:.1f}M tokens, best val {best:.3f}"
    )
    if device.type == "cuda":
        log(f"peak memory: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
    if args.save and master and not Path(args.save).exists():
        checkpoint(args.steps - 1, best)
        log(f"saved to {args.save}")
    elif args.save:
        log(f"best checkpoint at {args.save}")

    if ddp:
        dist.barrier()
        dist.destroy_process_group()


def show_sample(model, tok, device, autocast, prompt="Once upon a time", n=48) -> None:
    ids = tok(prompt, return_tensors="pt")["input_ids"].to(device)
    was_training = model.training
    with autocast:
        out = model.generate(ids, max_new_tokens=n, temperature=0.8, top_k=50)
    print(f"  sample: {tok.decode(out[0])[:300]!r}")
    model.train(was_training)


def sample(args) -> None:
    device = torch.device(args.device)
    model = TinyLM.load_checkpoint(args.load).to(device).eval()
    tok = load_tokenizer(model.cfg.tokenizer_name)
    _, autocast, _ = resolve_amp(device, args.amp)
    ids = tok(args.prompt, return_tensors="pt")["input_ids"].to(device)
    for i in range(args.num_samples):
        t0 = time.perf_counter()
        with autocast:
            out = model.generate(
                ids,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
            )
        dt = time.perf_counter() - t0
        n = out.shape[1] - ids.shape[1]
        print(f"--- sample {i + 1} ({n} tokens, {n / dt:.0f} tok/s) ---")
        print(tok.decode(out[0]))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    cuda = "cuda" if torch.cuda.is_available() else "cpu"

    p = sub.add_parser("prepare", help="tokenize TinyStories into data/*.bin")
    p.add_argument("--max-docs", type=int, default=300_000)
    p.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    p.add_argument("--overwrite", action="store_true")
    p.set_defaults(fn=prepare)

    t = sub.add_parser("train", help="pretrain the model")
    t.add_argument("--steps", type=int, default=6000)
    t.add_argument("--batch-size", type=int, default=16)
    t.add_argument("--seq-len", type=int, default=512)
    t.add_argument("--grad-accum", type=int, default=1)
    t.add_argument("--lr", type=float, default=6e-4)
    t.add_argument("--warmup", type=int, default=200)
    t.add_argument("--weight-decay", type=float, default=0.1)
    t.add_argument("--clip", type=float, default=1.0)
    t.add_argument("--amp", default="auto", choices=["auto", "bf16", "fp16", "off"])
    t.add_argument("--dim", type=int, help="override model width")
    t.add_argument("--depth", type=int, help="override model depth")
    t.add_argument("--chunk-size", type=int, help="override GDN chunk size")
    t.add_argument("--eval-every", type=int, default=250)
    t.add_argument("--eval-iters", type=int, default=20)
    t.add_argument("--sample-every-eval", action="store_true")
    t.add_argument("--log-every", type=int, default=25)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--resume", help="checkpoint to continue (model + optimizer + step)")
    t.add_argument("--save", default=DEFAULT_SAVE)
    t.add_argument("--max-minutes", type=float, help="stop and save before a time limit")
    t.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    t.add_argument("--no-checkpointing", action="store_true")
    t.add_argument("--device", default=cuda)
    t.set_defaults(fn=train)

    s = sub.add_parser("sample", help="generate from a checkpoint")
    s.add_argument("--load", default=DEFAULT_SAVE)
    s.add_argument("--prompt", default="Once upon a time")
    s.add_argument("--max-new-tokens", type=int, default=120)
    s.add_argument("--temperature", type=float, default=0.8)
    s.add_argument("--top-k", type=int, default=50)
    s.add_argument("--num-samples", type=int, default=3)
    s.add_argument("--amp", default="auto", choices=["auto", "bf16", "fp16", "off"])
    s.add_argument("--device", default=cuda)
    s.set_defaults(fn=sample)

    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
