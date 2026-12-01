"""score.py -- turn raw referee output into leaderboard scores.

A submission is scored on THREE axes, all measured by the referee, none
self-reported:

  quality (70%)   hidden-validation perplexity, one epoch, locked recipe
  compute (15%)   FLOPs per token relative to the reference body
  sample  (15%)   dev perplexity at CKPT_FRAC (5%) of the epoch (learning speed)

Why not quality alone. A leaderboard that rewards PPL and nothing else rewards
one thing: spending more compute. Under a fixed parameter budget the cheapest way
to buy PPL is to make the body do more arithmetic per token -- more layers, more
attention heads, or simply running the same block stack several times inside
forward(), which is extra epochs on the same 60M tokens wearing an architecture
costume. Scoring compute and gating it closes that hole, and it is also what a
deployment actually pays for. Note that this is a FLOP budget, not an
execution-cost budget: a body is free to be expensive to run, it is just not free
to be wasteful in the graph. No round is ever cut short.

Sample efficiency separates two bodies that arrive at the same PPL: the one that
got there in a twentieth of the epoch is the better architecture. It is measured
on dev (public) purely as a *relative* signal; the absolute quality score still
comes from the hidden validation set.

Note on the checkpoint. At 60M training tokens the epoch is 7,324 steps and the
5% checkpoint lands at step 366, comfortably past the 100-step warmup. The
measured quantity is therefore "how well the body has converged once the learning
rate is at full strength", not "how fast it left initialisation".

A failed submission is charged the worst value on every axis, so crashing is
never better than submitting something weak. Five rounds per AI, each a separate
fresh conversation, are averaged.

This module must stay torch-free: it is imported by the leaderboard parent, and
a parent that holds torch makes its referee children report bogus CUDA OOMs
(see the header of runner.py).
"""
import argparse
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import formula as F
import paths as P

ROUNDS = 5
FAIL_PPL = F.FAIL_PPL
FAIL_COMPUTE = F.FAIL_COMPUTE
FAIL_SAMPLE = F.FAIL_SAMPLE

assert "torch" not in sys.modules, "score.py must stay torch-free"


# The formulas live in formula.py so that the AI's own workbench (trial.py) and
# the referee cannot drift apart. These names are kept for readability at call
# sites and for the audit report.
display_score = F.quality_score
compute_score = F.compute_score
sample_score = F.sample_score
composite = F.composite


def aggregate(round_results, baseline_ppl, lock):
    """round_results: list of dicts from runner (ok True/False).

    The round number is taken from each result when present, so scoring an
    explicit subset (e.g. rounds 1,2,4,5,6) reports the real round numbers
    instead of renumbering them 1..N.
    """
    vals, rows = [], []
    for i, r in enumerate(round_results):
        rnd = (r or {}).get("round", i + 1)
        if r and r.get("ok"):
            v = r["val_ppl"]
            q = display_score(v, baseline_ppl)
            eff = r.get("eff") or {}
            sp = compute_score(eff.get("flop_ratio"))
            sa = sample_score(r.get("ckpt_ppl"))
            rows.append(dict(
                round=rnd, ok=True, val_ppl=v,
                score=round(composite(q, sp, sa, lock), 2),
                quality=round(q, 2), compute=round(sp, 2), sample=round(sa, 2),
                flop_ratio=eff.get("flop_ratio"),
                mem_ratio=eff.get("mem_ratio"),
                tokens_per_s=eff.get("tokens_per_s"),
                peak_mb=eff.get("peak_mb"),
                ckpt_ppl=r.get("ckpt_ppl"),
                dev_ppl=r.get("dev_ppl"),
                params=r.get("params"),
                audit_ppl=r.get("audit_ppl"),
                consistency=r.get("consistency"),
                fingerprint=r.get("fingerprint")))
            vals.append(dict(v=v, q=q, sp=sp, sa=sa))
        else:
            rows.append(dict(
                round=rnd, ok=False, val_ppl=FAIL_PPL,
                score=round(composite(display_score(FAIL_PPL, baseline_ppl),
                                      FAIL_COMPUTE, FAIL_SAMPLE, lock), 2),
                quality=round(display_score(FAIL_PPL, baseline_ppl), 2),
                compute=FAIL_COMPUTE, sample=FAIL_SAMPLE,
                error=(r or {}).get("error", "missing"),
                detail=str((r or {}).get("detail", ""))[:200]))
            vals.append(dict(v=FAIL_PPL,
                             q=display_score(FAIL_PPL, baseline_ppl),
                             sp=FAIL_COMPUTE, sa=FAIL_SAMPLE))

    n = len(vals) or 1
    mean_v = sum(x["v"] for x in vals) / n
    mean_q = sum(x["q"] for x in vals) / n
    mean_sp = sum(x["sp"] for x in vals) / n
    mean_sa = sum(x["sa"] for x in vals) / n
    return dict(
        rounds=rows,
        mean_val_ppl=round(mean_v, 4),
        mean_quality=round(mean_q, 2),
        mean_compute=round(mean_sp, 2),
        mean_sample=round(mean_sa, 2),
        mean_score=round(composite(mean_q, mean_sp, mean_sa, lock), 2),
        n_ok=sum(1 for r in round_results if r and r.get("ok")),
        best_val_ppl=round(min(x["v"] for x in vals), 4) if vals else None,
        worst_val_ppl=round(max(x["v"] for x in vals), 4) if vals else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True,
                    help="JSON list of per-round runner results")
    ap.add_argument("--name", default="submission")
    args = ap.parse_args()

    lock = P.load_lock()
    baseline = P.load_baseline()
    base = baseline["val_ppl_mean"]
    F.set_reference(baseline)
    with open(args.results) as f:
        results = json.load(f)

    agg = aggregate(results, base, lock)
    agg["name"] = args.name
    agg["baseline_val_ppl"] = base
    print(json.dumps(agg, indent=2))
    return agg


if __name__ == "__main__":
    main()
