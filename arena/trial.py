"""trial.py -- the AI's own workbench. Runs inside the AI's workspace.

What it does, in order:
  1. statically audits body.py (no files / network / pretrained weights)
  2. imports it, checks the [B,T,128] -> [B,T,128] contract
  3. counts parameters the paranoid way and enforces the budget band
  4. runs the causality probe (a non-causal body is rejected here, cheaply)
  5. trains ONE epoch on data/train.npy with the locked recipe
  6. reports dev PPL (data/dev.npy) -- the AI's feedback signal

It never touches holdout/. `--frac` trains a fraction of the epoch so an AI
can iterate cheaply while still using the exact same code path as scoring.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import common as C
import formula as F
import refbody


def _score_helpers():
    """The scoring formulas, imported from the same module the referee uses."""
    return F


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--body", default="body.py")
    # Deliberately NOT one of lock.json's SEEDS. Those are the seeds the referee
    # uses to score rounds 1..5, so iterating on a seed the referee will later
    # use would tune the design against the exact initialisation it is graded on.
    # 12345 is outside the scoring set, so a dev number obtained here is an
    # honest estimate rather than a fitted one. Pass --seed explicitly to
    # reproduce a specific run.
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--frac", type=float, default=0.0,
                    help="fraction of the epoch to train, e.g. 0.1 for a short smoke run")
    ap.add_argument("--no-train", action="store_true",
                    help="contract + budget + causality only")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    lock = C.load_lock()
    body_path = os.path.abspath(args.body)
    if not os.path.exists(body_path):
        raise SystemExit(f"body file not found: {body_path}")

    ok, why = C.audit_source(body_path)
    if not ok:
        raise SystemExit(f"AUDIT FAIL: {why}")
    print(f"[audit] ok ({os.path.basename(body_path)})", flush=True)

    # ---- import body.py ----
    import importlib.util
    spec = importlib.util.spec_from_file_location("submitted_body", body_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["submitted_body"] = mod
    spec.loader.exec_module(mod)
    if not hasattr(mod, "Body"):
        raise SystemExit("body.py must define a class named Body")
    Body = mod.Body

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    body = Body()
    if not isinstance(body, torch.nn.Module):
        raise SystemExit("Body() must return a torch.nn.Module")

    # ---- contract ----
    # Uses torch.zeros, not torch.randn: the probe must not consume RNG, because
    # the Shell below has to initialise exactly as the referee/baseline do
    # (seed -> Body -> Shell). A randn here shifts wte/wpe/head initialisation
    # and your dev PPL would silently describe a different model than the one
    # you are actually scored on.
    body.eval()
    with torch.no_grad():
        probe = torch.zeros(2, lock["CTX"], lock["d_model"])
        try:
            out = body(probe)
        except Exception as e:
            raise SystemExit(f"forward() failed on [2,{lock['CTX']},"
                             f"{lock['d_model']}]: {type(e).__name__}: {e}")
    if not isinstance(out, torch.Tensor):
        raise SystemExit(f"forward() must return a Tensor, got {type(out).__name__}")
    if tuple(out.shape) != (2, lock["CTX"], lock["d_model"]):
        raise SystemExit(f"forward() shape {(2, lock['CTX'], lock['d_model'])} "
                         f"required, got {tuple(out.shape)}")
    if not torch.isfinite(out).all():
        raise SystemExit("forward() returned non-finite values on a random input")
    print(f"[contract] ok  out {tuple(out.shape)}", flush=True)

    # ---- budget ----
    try:
        n_p, n_b = C.check_budget(body, lock, "build", module=mod)
    except RuntimeError as e:
        raise SystemExit(f"BUDGET FAIL: {e}")
    print(f"[budget] params {n_p:,} in [{lock['B_PARAM_MIN']:,},"
          f"{lock['B_PARAM_MAX']:,}]  buffers {n_b:,}  "
          f"total {n_p + n_b:,} / {lock['B_TOTAL_MAX']:,}", flush=True)

    shell = C.Shell(body, lock["V"], lock["CTX"], lock["d_model"]).cuda()
    shell.eval()

    # ---- causality ----
    dev = C.load_split("dev")
    caus = C.causality_check(shell, dev, lock)
    print(f"[causality] head_rel {caus['head_rel']:.2e} "
          f"tail_delta {caus['tail_max_abs']:.2e} "
          f"-> {'ok' if caus['ok'] else 'FAIL'}", flush=True)
    if not caus["ok"]:
        raise SystemExit(
            "CAUSALITY FAIL: position t must not depend on tokens after t. "
            "Do not use future tokens, do not shift h, do not touch data.")

    if args.no_train:
        print(json.dumps(dict(params=n_p, buffers=n_b, causality=caus,
                              ok=True), indent=2))
        return

    # ---- compute cost, vs the reference body ----
    # 15% of the final score and a hard gate: more than 2x the reference's FLOPs
    # per token is a rejection. Measured in FLOPs, a deterministic property of the
    # graph. Doing more arithmetic to buy PPL is not an architecture win.
    ref_fpt = None
    for _p in (os.path.join(C.DATA, "baseline.json"),
               os.path.join(C.ROOT, "baseline.json")):
        try:
            with open(_p) as f:
                ref_fpt = json.load(f).get("ref_flops_per_token")
            if ref_fpt:
                break
        except Exception:
            continue
    try:
        eff = C.efficiency_report(shell, lock, C.load_split("train"),
                                  refbody.build_body, ref_flops=ref_fpt)
        print(f"[compute] {eff['flops_per_token']:.4e} FLOPs/token vs reference "
              f"{eff['ref_flops_per_token']:.4e} = {eff['flop_ratio']:.3f}x "
              f"({'ok' if eff['compute_ok'] else 'TOO MUCH'})", flush=True)
        if not eff["ok"]:
            print(f"\nThis body does {eff['flop_ratio']:.2f}x the reference's "
                  f"arithmetic per token (limit {lock['EFF_FLOP_MAX']}x). "
                  f"The referee will reject it. Reduce the work per token.")
            print("\n===== RESULT =====")
            print(json.dumps(dict(params=n_p, buffers=n_b, eff=eff,
                                  ok=False, reason="compute gate failed"),
                             indent=2))
            return
    except RuntimeError as e:
        print(f"[compute] FAILED: {e}")
        return

    # ---- train ----
    train_arr = C.load_split("train")
    if args.frac > 0:
        n_keep = int(len(train_arr) * args.frac)
        n_keep = max(lock["CTX"] * lock["BATCH"] * 4, (n_keep // lock["CTX"]) * lock["CTX"])
        train_arr = train_arr[:n_keep]
        print(f"[frac] using {len(train_arr)} / {lock['TRAIN_TOKENS']} train tokens",
              flush=True)

    ck = {}

    def _ckpt():
        p, _ = C.eval_ppl(shell, dev, lock)
        ck["ckpt_ppl"] = round(p, 4)
        print(f"[sample] dev PPL at {lock['CKPT_FRAC']:.0%} of epoch: "
              f"{p:.4f}", flush=True)

    shell.train()
    stats = C.train(shell, body, lock, train_arr, args.seed,
                    log=lambda m: print(m, flush=True),
                    ckpt_frac=lock["CKPT_FRAC"], ckpt_fn=_ckpt)
    dev_ppl, ntok = C.eval_ppl(shell, dev, lock)
    caus = C.causality_check(shell, dev, lock)
    fp = C.fingerprint(shell, lock)

    # same weights, same data, twice: a stochastic eval path must not be scored
    dev_ppl2, _ = C.eval_ppl(shell, dev, lock)
    ratio = max(dev_ppl, dev_ppl2) / max(1e-9, min(dev_ppl, dev_ppl2))
    if ratio > lock["EFF_CONSISTENCY_MAX"]:
        print(f"\n[sample] NONDETERMINISTIC eval: {dev_ppl:.4f} vs "
              f"{dev_ppl2:.4f} on identical weights (ratio {ratio:.3f})")
        print("Evaluation must be deterministic: no dropout, no random branches, "
              "no training-mode behaviour at eval time.")

    res = dict(
        params=n_p, buffers=n_b,
        steps=stats["steps"], tokens=stats["tokens"],
        first_loss=stats["first_loss"], last_loss=stats["last_loss"],
        dev_ppl=round(dev_ppl, 4), dev_tokens=ntok,
        ckpt_ppl=ck.get("ckpt_ppl"),
        eval_deterministic=round(ratio, 4),
        eff=eff,
        causality_ok=caus["ok"], causality_rel=caus["head_rel"],
        fingerprint=fp, seed=args.seed, frac=args.frac,
    )
    print("\n===== RESULT =====")
    print(json.dumps(res, indent=2))

    # baseline.json lives at the workspace root (make_workspace.py puts it there)
    # but data/baseline.json is where the referee keeps it. Accept either.
    base_path = os.path.join(C.DATA, "baseline.json")
    if not os.path.exists(base_path):
        alt = os.path.join(C.ROOT, "baseline.json")
        if os.path.exists(alt):
            base_path = alt
    if os.path.exists(base_path) and not args.frac:
        with open(base_path) as f:
            base = json.load(f)
        F.set_reference(base)
        b = base["val_ppl_mean"]
        q = 100.0 * b / dev_ppl
        sc = F.compute_score(eff["flop_ratio"])
        sa = F.sample_score(ck.get("ckpt_ppl"))
        print(f"\nreference val PPL {b:.4f}  (your dev PPL {dev_ppl:.4f})")
        if base.get("dev_ppl_mean"):
            print(f"dev/baseline_dev ratio "
                  f"{dev_ppl / base['dev_ppl_mean']:.4f}  "
                  f"(a persistent gap here means you are fitting dev)")
        print(f"estimated quality {q:.2f}   compute {sc:.2f}   "
              f"sample {sa:.2f}")
        print(f"estimated composite {F.composite(q, sc, sa, lock):.2f}  "
              f"(reference = 100.00)")
        print("note: quality here is estimated from dev; the real score uses "
              "the hidden validation set.")

    if args.out:
        with open(args.out, "w") as f:
            json.dump(res, f, indent=2)
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
