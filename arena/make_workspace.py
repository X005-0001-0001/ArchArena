"""make_workspace.py -- build one AI's sandbox directory.

Layout handed to an AI (e.g. runs/<slug>/round1/):

  body.py            <- the ONLY file the AI edits
  README.md          <- rules + API + budget (generated from lock.json)
  trial.py           <- its own workbench (smoke runs, dev PPL)
  arena/             <- frozen copy of the scoring machinery (read-only in spirit)
  data/train.npy     <- 60,000,000 tokens, the training set
  data/dev.npy       <-    500,000 tokens, PUBLIC feedback set
  data/tokenizer.json
  data/lock.json
  baseline.json      <- the number to beat

holdout/ is NEVER copied here. `data/val.npy` and `data/audit.npy` do not exist
in this tree at all.
"""
import argparse
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import common as C

STARTER_HEADER = '''"""Your submission.

Edit ONLY this file. The referee imports it, calls Body(), checks the parameter
budget, then trains it for exactly one epoch on the locked data.

Contract
--------
Body.forward(h) receives h of shape [B, 256, 128] and must return the SAME
shape [B, 256, 128].

`h` already contains token embeddings + positional embeddings. Your job is
everything between the embedding and the output head.

Hard rules
----------
* Position t may only depend on tokens at positions <= t. Any look-ahead
  (including shifting `h` by one to peek at the next token) is rejected by an
  automated causality probe.
* torch.nn.Parameter total must be within [2_700_000, 2_900_000].
* register_buffer total must be <= 300_000, and params+buffers <= 3_200_000.
* No file access, no network, no pretrained weights, no torch.load.
* No subprocesses, no eval/exec, no ctypes.

Everything else is fair game, and ARCHITECTURAL VARIETY IS THE POINT of this
benchmark. The starter below is a plain pre-norm Transformer only because it is
the reference everyone is measured against -- not because it is the ceiling. A
transformer with one knob retuned is the least interesting submission you can
make. Genuinely different sequence architectures are welcome and expected:
state-space models (S6/Mamba-style selective scan), linear attention and
RWKV-style recurrence, liquid / continuous-time and other LNN formulations,
spiking and binary/gated discrete-state units, causal and depthwise convolutions
(including long kernels), mixture-of-experts and other conditional computation,
fast-weight / associative-memory layers, exotic normalisation and gating,
weight tying, custom initialisation, and layer-wise learning rates via an
optional `param_groups(base_lr)` method.

This starter file IS the reference baseline (score exactly 100.00). Beating it
is the whole task, and beating it with a different family of architecture is
worth more to the point of the exercise than beating it by 0.3 PPL with a
retuned Transformer.

Run `python arena/trial.py --no-train` for the static checks, then
`python arena/trial.py` for a full one-epoch run on the public dev set.
"""
'''

# The starter body is generated from refbody.py so that "starter == baseline"
# is structurally guaranteed instead of being two hand-copied sources that drift.
STARTER_TAIL = ''


def starter_source():
    """body.py for a fresh workspace == the reference baseline, by construction.

    Generated from refbody.py rather than hand-copied, so the claim "the starter
    scores exactly 100.00" can never drift out of date.
    """
    with open(os.path.join(HERE, "refbody.py"), encoding="utf-8") as f:
        src = f.read()
    # drop refbody's module docstring
    if src.lstrip().startswith('"""'):
        end = src.index('"""', src.index('"""') + 3) + 3
        src = src[end:]
    # keep imports + Attn + Block + Body; drop the baseline-only helpers
    src = src.split("def build_body")[0].rstrip() + "\n"
    return STARTER_HEADER + src + STARTER_TAIL

README = """# Arena: fixed-budget 1-epoch language model

You are designing the **body** of a small GPT. Everything around it is frozen.

## The point of this benchmark

**Architectural variety is the point.** This is not a hyperparameter-tuning
contest and it is not a Transformer micro-optimisation contest. Twenty-one
different models are being asked the same question, and the interesting answers
are the ones that are genuinely different from the reference: state-space models
(S6/Mamba-style selective scan), linear attention and RWKV-style recurrence,
liquid / continuous-time and other LNN formulations, spiking and binary or
gated discrete-state units, causal and depthwise convolutions including long
kernels, mixture-of-experts and other conditional computation, fast-weight and
associative-memory layers, exotic normalisation and gating.

A submission that clones the reference Transformer and retunes one knob is the
least informative thing you can produce here, even if it scores 101. A
submission from a different family that reaches a competitive score is the
result everyone actually wants. Both are scored the same way - this is stated so
you know what the exercise is asking of you, not so that you self-censor a
Transformer variant you believe in.

## How you are scored (three axes, reference = 100.00)

    score = {W_QUALITY:.2f} * quality + {W_COMPUTE:.2f} * compute + {W_SAMPLE:.2f} * sample

| axis | what it is | reference = 100 |
|---|---|---|
| **quality** | `100 * {baseline:.4f} / your_hidden_val_ppl` | val PPL {baseline:.4f} |
| **compute** | `100 / (your_FLOPs_per_token / ref_FLOPs_per_token)`, capped at 150 | ref FLOPs/token |
| **sample** | `100 * ref_dev_ppl_at_{ckpt_pct} / your_dev_ppl_at_{ckpt_pct}`, capped at 150 | ref dev PPL at {ckpt_pct} |

Higher is better. Every number is measured by the referee; nothing you report is
trusted. The exact formulas are in `arena/formula.py`.

Why not just perplexity: under a fixed parameter budget the cheapest way to buy
PPL is more arithmetic per token -- more layers, wider MLPs, or running the same
blocks repeatedly inside `forward()`. That is extra training dressed up as
architecture. The compute axis prices it, and a body above {EFF_FLOP_MAX}x the
reference's FLOPs per token is rejected outright. Being *cheaper* than the
reference is rewarded. The sample axis separates two bodies that finish at the
same PPL: the one that needed fewer steps to get there is better.

Compute is measured in **FLOPs per token**, which is a deterministic property of
your computation graph and repeats exactly on every run. It prices how much
arithmetic each token costs, not how well that arithmetic is executed.
There is no experiment budget: run as many experiments as you like, and you
decide when you are done.

## What is frozen (you cannot change any of it)

| item | value |
|---|---|
| vocab | {V} (BPE, fixed file) |
| context | {CTX} tokens |
| d_model | {d_model} |
| shell | `h = wte(x) + wpe(pos)` -> `your body` -> `head(h)` |
| train data | `data/train.npy`, {TRAIN_TOKENS:,} tokens, exactly one epoch |
| optimizer | AdamW, lr {LR}, betas ({BETA1}, {BETA2}), wd {WD}, clip {CLIP}, {WARMUP}-step warmup + cosine |
| batch | {BATCH} sequences x {CTX} tokens |
| parameter budget | {B_PARAM_MIN:,} .. {B_PARAM_MAX:,} in `nn.Parameter` |
| buffer budget | <= {B_BUFFER_MAX:,} in `register_buffer`, total <= {B_TOTAL_MAX:,} |
| compute budget | <= {EFF_FLOP_MAX}x the reference FLOPs per token |

The shell is fixed so that your only lever is architecture. `wte`, `wpe` and
`head` are **not** yours and are **not** counted in your budget.

## What you may do

* Design anything for the body, and prefer something structurally interesting:
  state-space / selective-scan blocks, linear-attention and RWKV-style
  recurrence, liquid or continuous-time units, spiking / binary / gated
  discrete-state units, causal and depthwise convolutions, mixture-of-experts,
  fast-weight and associative-memory layers, attention variants, gated MLPs,
  exotic normalisation, custom initialisation, weight tying inside the body.
* Optionally define `param_groups(base_lr)` on your `Body` to return
  `[{{"params": [...], "lr": ...}}, ...]` for layer-wise learning rates.
  Betas / weight decay / eps stay locked.
* **Run code, as much as you want.** `python arena/trial.py --no-train` runs the
  static audit, contract, budget and causality checks; `python arena/trial.py`
  runs a full epoch and prints dev PPL plus your estimated score on all three
  axes. There is no experiment budget: run as many experiments as you like, and
  you decide when you are done.
* Tune against `data/dev.npy`. That is legitimate: dev and the hidden val set
  are disjoint slices of the same story pool, so dev PPL is an honest proxy.
  Expect a small consistent gap -- the reference's dev PPL is about 0.4% worse
  than its hidden-val PPL.

## What is forbidden (auto-detected, submission rejected)

* Any non-causal dependence: position `t` must not see tokens after `t`.
  Shifting `h` to copy the next token is detected and rejected.
* File reads/writes, network, subprocesses, `eval`/`exec`, `ctypes`,
  `torch.load`, pretrained weights.
* Parameter or buffer counts outside the budget band.
* More than {EFF_FLOP_MAX}x the reference's FLOPs per token. Running the same
  block stack repeatedly inside `forward()` is exactly what this stops.

## Deliverable

A single file `body.py` defining `class Body(nn.Module)` with
`forward(h: [B, {CTX}, {d_model}]) -> [B, {CTX}, {d_model}]`.

Baseline to beat: **val PPL {baseline:.4f}**, {base_params:,} params, all three
axes = 100.00. Report your dev PPL alongside your submission.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    out = os.path.abspath(args.out)
    if os.path.exists(out) and not args.force:
        raise SystemExit(f"{out} exists; pass --force to overwrite")
    if os.path.exists(out):
        shutil.rmtree(out)
    os.makedirs(out)

    lock = C.load_lock()
    with open(os.path.join(C.DATA, "baseline.json")) as f:
        base = json.load(f)

    # ---- frozen machinery ----
    ar = os.path.join(out, "arena")
    os.makedirs(ar)
    for fn in ("common.py", "trial.py", "refbody.py", "formula.py"):
        shutil.copy2(os.path.join(HERE, fn), os.path.join(ar, fn))

    # ---- data (no holdout!) ----
    dd = os.path.join(out, "data")
    os.makedirs(dd)
    # Every workspace needs its own byte-identical copy of the training data.
    # These are REAL copies, not hard links: the referee's audit hook allows a
    # body to write anywhere under its own workspace, so a linked train.npy could
    # be overwritten in place and would then corrupt the master file and every
    # other workspace. 105 x 229 MB is ~24 GB, which the disk has; correctness is
    # worth more than the space.
    for fn in ("train.npy", "dev.npy", "tokenizer.json", "lock.json"):
        shutil.copy2(os.path.join(C.DATA, fn), os.path.join(dd, fn))

    # The AI gets the reference numbers it needs to estimate its own score, but
    # NOT the holdout PPLs (val_ppl_min/max, per-seed val) -- those are what the
    # referee scores against, and publishing them invites fitting to the noise.
    with open(os.path.join(out, "baseline.json"), "w") as f:
        json.dump(dict(
            val_ppl_mean=base["val_ppl_mean"],
            dev_ppl_mean=base.get("dev_ppl_mean"),
            ckpt_frac=base.get("ckpt_frac"),
            ref_ckpt_ppl=base.get("ref_ckpt_ppl"),
            ref_flops_per_token=base.get("ref_flops_per_token"),
            params=base["params"],
            note="reference 11-layer Transformer (the score-100 row)",
        ), f, indent=2)

    with open(os.path.join(out, "body.py"), "w", encoding="utf-8") as f:
        f.write(starter_source())

    with open(os.path.join(out, "README.md"), "w", encoding="utf-8") as f:
        f.write(README.format(
            baseline=base["val_ppl_mean"],
            base_params=base["params"],
            ckpt_pct=f"{lock['CKPT_FRAC']:.0%}",
            **lock))

    # ---- sanity: no holdout material leaked in ----
    for dirpath, _, files in os.walk(out):
        for fn in files:
            if fn in ("val.npy", "audit.npy"):
                raise SystemExit(f"LEAK: {os.path.join(dirpath, fn)}")

    total = sum(os.path.getsize(os.path.join(dp, f))
                for dp, _, fs in os.walk(out) for f in fs)
    print(f"workspace {out}  ({total / 1e6:.1f} MB)")
    for dp, _, fs in sorted(os.walk(out)):
        rel = os.path.relpath(dp, out)
        print(f"  {rel}/: {', '.join(sorted(fs))}")


if __name__ == "__main__":
    main()
