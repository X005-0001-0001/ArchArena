"""Compute the reference baseline: refbody.py trained once per locked seed.

Writes data/baseline.json:
  per-seed dev / val / audit PPL, mean val PPL, and the speed numbers that
  justify the harness time budget. The headline number a submission is
  compared against is `val_ppl_mean`.
"""
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import common as C
from refbody import Body


def run_one(seed, lock, train, dev, val, audit):
    torch.manual_seed(seed)
    np.random.seed(seed)
    body = Body(lock["d_model"])
    n_p, n_b = C.check_budget(body, lock, f"seed{seed}")
    shell = C.Shell(body, lock["V"], lock["CTX"], lock["d_model"]).cuda()
    # measure the reference's own dev PPL at the sample-efficiency checkpoint, so
    # the sample axis can be normalised to "the reference scores 100". This does
    # not consume the global RNG, so it cannot disturb the seed -> Body -> Shell
    # ordering that makes this baseline reproducible.
    ck = {}

    def _ckpt():
        p, _ = C.eval_ppl(shell, dev, lock)
        ck["ckpt_ppl"] = round(p, 4)

    stats = C.train(shell, body, lock, train, seed,
                    ckpt_frac=lock["CKPT_FRAC"], ckpt_fn=_ckpt)
    d, _ = C.eval_ppl(shell, dev, lock)
    v, _ = C.eval_ppl(shell, val, lock)
    a, _ = C.eval_ppl(shell, audit, lock)
    caus = C.causality_check(shell, dev, lock)
    fp = C.fingerprint(shell, lock)
    out = dict(seed=seed, params=n_p, buffers=n_b, train=stats,
               dev_ppl=d, ckpt_ppl=ck.get("ckpt_ppl"),
               val_ppl=v, audit_ppl=a, causality=caus, fingerprint=fp)
    del shell, body
    torch.cuda.empty_cache()
    return out


def measure_ref_flops(lock, train):
    """FLOPs per token for one reference train step. Deterministic: the referee
    reuses this number instead of re-measuring the reference every round."""
    import refbody
    ctx, bs = lock["CTX"], lock["BATCH"]
    rng = np.random.default_rng(20261128)
    starts = rng.integers(0, (len(train) - 1) // ctx, size=bs)
    xs = np.stack([train[i * ctx:(i + 1) * ctx] for i in starts])
    ys = np.stack([train[i * ctx + 1:(i + 1) * ctx + 1] for i in starts])
    x = torch.from_numpy(xs).cuda()
    y = torch.from_numpy(ys).long().cuda()
    torch.manual_seed(0)
    body = refbody.build_body()
    shell = C.Shell(body, lock["V"], ctx, lock["d_model"]).cuda()
    fpt, total = C.count_flops(shell, lock, x, y)
    del shell, body
    torch.cuda.empty_cache()
    return fpt, total


def main():
    lock = C.load_lock()
    train = C.load_split("train")
    dev = C.load_split("dev")
    val = C.load_split("val")
    audit = C.load_split("audit")
    print(f"train {len(train)} dev {len(dev)} val {len(val)} audit {len(audit)}",
          flush=True)

    runs = []
    for seed in lock["SEEDS"]:
        r = run_one(seed, lock, train, dev, val, audit)
        runs.append(r)
        print(f"seed {seed}: params {r['params']} "
              f"dev {r['dev_ppl']:.4f} val {r['val_ppl']:.4f} "
              f"audit {r['audit_ppl']:.4f} causal_ok {r['causality']['ok']} "
              f"fp {r['fingerprint']}", flush=True)

    vals = [r["val_ppl"] for r in runs]
    devs = [r["dev_ppl"] for r in runs]
    cks = [r["ckpt_ppl"] for r in runs if r["ckpt_ppl"]]
    # The reference's dev PPL at the sample-efficiency checkpoint. formula.py
    # divides by this, so "reached the reference's PPL at 5% of the epoch" is
    # exactly 100. It also keeps the progress diagnostic for the audit report.
    ck_mean = float(np.mean(cks)) if cks else None
    ref_prog = None
    if ck_mean and devs:
        start = 4096.0
        dev_mean = float(np.mean(devs))
        if start > dev_mean:
            ref_prog = (start - ck_mean) / (start - dev_mean)

    ref_fpt, ref_ftot = measure_ref_flops(lock, train)
    print(f"\nreference FLOPs/token = {ref_fpt:.4e}  "
          f"(one step {ref_ftot:.4e})", flush=True)

    out = dict(
        note="Reference body: arena/refbody.py, 11-layer Transformer, d=128.",
        params=runs[0]["params"],
        seeds=lock["SEEDS"],
        ckpt_frac=lock["CKPT_FRAC"],
        ref_flops_per_token=ref_fpt,
        ref_total_flops=ref_ftot,
        runs=runs,
        val_ppl_mean=float(np.mean(vals)),
        val_ppl_min=float(np.min(vals)),
        val_ppl_max=float(np.max(vals)),
        val_ppl_std=float(np.std(vals)),
        dev_ppl_mean=float(np.mean(devs)),
        ckpt_ppl_mean=ck_mean,
        ref_ckpt_ppl=ck_mean,
        ref_progress_at_frac=ref_prog,
    )
    path = os.path.join(C.DATA, "baseline.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nval_ppl_mean = {out['val_ppl_mean']:.4f}  "
          f"(min {out['val_ppl_min']:.4f} max {out['val_ppl_max']:.4f} "
          f"std {out['val_ppl_std']:.4f})", flush=True)
    print(f"wrote {path}", flush=True)


if __name__ == "__main__":
    main()
