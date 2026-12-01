"""leaderboard.py -- the operator's single entry point.

Workflow (everything below is ONE command for the operator):

    python arena/leaderboard.py score --ai claude --rounds 5

Reads submissions/<ai>/round1/body.py ... round5/body.py, scores each on the
hidden validation set through runner.py, aggregates with score.py, appends to
leaderboard.json and re-renders LEADERBOARD.md.

    python arena/leaderboard.py render
    python arena/leaderboard.py new --ai claude      # create 5 empty round dirs

HARD CONSTRAINT: this parent process must never import torch (see the header of
runner.py). Everything here is stdlib + paths.py. The torch work happens in
runner's child processes.
"""
import argparse
import json
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import paths as P
import score as S

SUBMISSIONS = os.path.join(ROOT, "submissions")
LEADERBOARD_JSON = os.path.join(ROOT, "leaderboard.json")
LEADERBOARD_MD = os.path.join(ROOT, "LEADERBOARD.md")

assert "torch" not in sys.modules, "leaderboard.py must stay torch-free"


# ------------------------------------------------------------------ helpers

def parse_rounds(spec, total=None):
    """Parse a round specification into a list of round numbers.

    Accepts either a count ("5" -> [1,2,3,4,5]) or an explicit list
    ("1,2,4,5,6"). The list form exists so a round that was run under
    conditions you do not trust (an interrupted-and-resumed session, say) can
    be dropped from the mean without discarding the whole submission.

    Ranges are allowed: "1-3,5" -> [1,2,3,5].
    """
    spec = str(spec).strip()
    if "," in spec or "-" in spec:
        out = []
        for part in spec.split(","):
            part = part.strip()
            if not part:
                continue
            if "-" in part:
                a, b = part.split("-", 1)
                a, b = int(a), int(b)
                if b < a:
                    raise ValueError(f"bad range {part!r}")
                out.extend(range(a, b + 1))
            else:
                out.append(int(part))
        seen, uniq = set(), []
        for r in out:
            if r < 1:
                raise ValueError(f"round numbers start at 1, got {r}")
            if r not in seen:
                seen.add(r)
                uniq.append(r)
        if not uniq:
            raise ValueError(f"no rounds in {spec!r}")
        return uniq
    n = int(spec)
    if n < 1:
        raise ValueError("rounds must be >= 1")
    return list(range(1, n + 1))


def round_dir(ai, rnd):
    return os.path.join(SUBMISSIONS, ai, f"round{rnd}")


def find_body(ai, rnd):
    """Accepts body.py at the round root or in a nested folder (the AI may hand
    back a whole directory). Prefers the shallowest match."""
    base = round_dir(ai, rnd)
    if not os.path.isdir(base):
        return None
    exact = os.path.join(base, "body.py")
    if os.path.isfile(exact):
        return exact
    hits = []
    for dirpath, _dirnames, filenames in os.walk(base):
        if "body.py" in filenames:
            hits.append(os.path.join(dirpath, "body.py"))
    if not hits:
        return None
    hits.sort(key=lambda p: p.count(os.sep))
    return hits[0]


def duplicate_rounds(ai, rounds):
    """Pairs of round numbers whose submitted bodies are byte-identical.

    A copy is not a design. Two identical rounds mean the mean is really a
    mean with one vote counted twice, so this is reported rather than silently
    averaged in. `rounds` is a list of round numbers (see parse_rounds).
    """
    import hashlib
    seen = {}
    for rnd in rounds:
        body = find_body(ai, rnd)
        if body is None:
            continue
        h = hashlib.sha256(open(body, "rb").read()).hexdigest()
        seen.setdefault(h, []).append(rnd)
    pairs = []
    for rnds in seen.values():
        for i in range(len(rnds)):
            for j in range(i + 1, len(rnds)):
                pairs.append((rnds[i], rnds[j]))
    return sorted(pairs)


def load_board():
    if os.path.exists(LEADERBOARD_JSON):
        with open(LEADERBOARD_JSON, encoding="utf-8") as f:
            return json.load(f)
    return {"baseline_val_ppl": None, "entries": []}


def save_board(board):
    with open(LEADERBOARD_JSON, "w", encoding="utf-8") as f:
        json.dump(board, f, indent=2, ensure_ascii=False)


# ------------------------------------------------------------------ commands

def cmd_new(args):
    rounds = parse_rounds(args.rounds)
    for rnd in rounds:
        d = round_dir(args.ai, rnd)
        os.makedirs(d, exist_ok=True)
        readme = os.path.join(d, "PUT_BODY_PY_HERE.txt")
        if not os.path.exists(readme):
            with open(readme, "w", encoding="utf-8") as f:
                f.write(
                    f"Paste the body.py from conversation #{rnd} of {args.ai} "
                    f"into this folder, as body.py.\n\n"
                    "One conversation = one round. Do not reuse a body.py from "
                    "another round: that would fake reproducibility.\n"
                )
        print(f"created {d}")
    print(f"\nNow paste {len(rounds)} body.py files, then run:\n"
          f"  python arena/leaderboard.py score --ai {args.ai}")


def cmd_score(args):
    import runner  # torch-free by design; torch loads only inside its children

    baseline = P.load_baseline()
    if baseline is None:
        print("ERROR: data/baseline.json missing. Run baseline.py first.")
        return 1
    base_ppl = baseline["val_ppl_mean"]
    S.F.set_reference(baseline)
    lock = P.load_lock()
    seeds = lock["SEEDS"]

    board = load_board()
    board["baseline_val_ppl"] = base_ppl

    # Independence check. Five rounds are only a meaningful average if they are
    # five independent attempts; if two rounds submit byte-identical bodies, one
    # of them was copied rather than designed, and the mean is no longer the mean
    # of five samples. This does not reject -- the score is still the score -- but
    # it records the fact so the report can show it.
    rounds = parse_rounds(args.rounds)
    dup = duplicate_rounds(args.ai, rounds)
    if dup:
        print("WARNING: rounds submitted identical bodies:")
        for a, b in dup:
            print(f"  round {a} and round {b} are byte-identical")
        print("  The mean is only meaningful for independent attempts.")
        print()

    results = []
    for rnd in rounds:
        body = find_body(args.ai, rnd)
        if body is None:
            print(f"round {rnd}: NO body.py found -> charged {S.FAIL_PPL}")
            results.append(dict(ok=False, error="missing_submission"))
            continue
        seed = seeds[(rnd - 1) % len(seeds)]
        print(f"round {rnd}: scoring {body} (seed {seed}) ...", flush=True)
        r = runner.score_submission(body, seed)
        r["round"] = rnd
        r["seed"] = seed
        r["body_path"] = os.path.relpath(body, ROOT)
        if r.get("ok"):
            eff = r.get("eff") or {}
            print(f"  -> val_ppl {r['val_ppl']:.4f}  "
                  f"quality {S.display_score(r['val_ppl'], base_ppl):.2f}  "
                  f"flops {eff.get('flop_ratio', float('nan')):.2f}x  "
                  f"params {r['params']}", flush=True)
        else:
            print(f"  -> REJECTED {r.get('error')}: "
                  f"{str(r.get('detail',''))[:120]}", flush=True)
        results.append(r)

    agg = S.aggregate(results, base_ppl, lock)
    entry = dict(
        ai=args.ai,
        scored_at=time.strftime("%Y-%m-%d %H:%M:%S"),
        baseline_val_ppl=base_ppl,
        rounds=results,
        **{k: agg[k] for k in ("mean_val_ppl", "mean_score", "mean_quality",
                               "mean_compute", "mean_sample", "n_ok",
                               "best_val_ppl", "worst_val_ppl")},
    )

    board["entries"] = [e for e in board["entries"] if e["ai"] != args.ai]
    board["entries"].append(entry)
    board["entries"].sort(key=lambda e: -e["mean_score"])
    save_board(board)
    render(board)

    print(f"\n=== {args.ai} ===")
    print(f"mean val PPL {agg['mean_val_ppl']:.4f}   "
          f"quality {agg['mean_quality']:.2f}  "
          f"compute {agg['mean_compute']:.2f}  "
          f"sample {agg['mean_sample']:.2f}  "
          f"-> score {agg['mean_score']:.2f}   ok {agg['n_ok']}/{len(rounds)}")
    print(f"wrote {LEADERBOARD_JSON} and {LEADERBOARD_MD}")
    return 0


def render(board):
    base = board.get("baseline_val_ppl")
    lock = P.load_lock()
    S.F.set_reference(P.load_baseline())
    wq = lock.get("W_QUALITY", 0.7)
    wc = lock.get("W_COMPUTE", 0.15)
    wp = lock.get("W_SAMPLE", 0.15)
    lines = ["# AI Architecture Leaderboard", ""]
    if base:
        lines += [f"Baseline (11-layer Transformer, `arena/refbody.py`): "
                  f"**val PPL {base:.4f}** = score **100.00**", ""]
    lines += [
        f"**Score = {wq:.0%} quality + {wc:.0%} compute + {wp:.0%} sample "
        f"efficiency.** All three are measured by the referee; none is "
        f"self-reported. Higher is better, reference = 100.00.",
        "",
        "* **quality** = `100 x baseline_val_ppl / val_ppl` on a hidden "
        "validation set the AI never sees.",
        "* **compute** = `100 / (body FLOPs per token / reference FLOPs per "
        f"token)`, capped at 150. A body doing more than "
        f"{lock['EFF_FLOP_MAX']}x the reference's arithmetic is rejected. "
        "FLOPs are a property of the graph and repeat bit-identically, so this "
        "axis is deterministic.",
        f"* **sample** = `100 x reference dev PPL / body dev PPL`, both measured "
        f"at {lock['CKPT_FRAC']:.0%} of the epoch. It separates two bodies that "
        "end at the same PPL: the one that needed fewer training steps to get "
        "there is the better architecture.",
        "",
        f"Each AI submits {S.ROUNDS} rounds; each round is an independent "
        "fresh conversation, trained and audited separately. "
        f"A rejected round is charged the worst value on every axis.",
        "",
        "| # | AI | Score | Quality | Compute | Sample | Mean val PPL | "
        "Best | Worst | OK | Params |",
        "|--:|---|------:|--------:|--------:|-------:|-------------:|"
        "-----:|------:|---:|-------:|",
    ]
    for i, e in enumerate(board.get("entries", []), 1):
        params = "?"
        for r in e.get("rounds", []):
            if r.get("ok") and r.get("params"):
                params = f"{r['params']:,}"
                break
        lines.append(
            f"| {i} | {e['ai']} | **{e['mean_score']:.2f}** | "
            f"{e.get('mean_quality', 0):.2f} | {e.get('mean_compute', 0):.2f} | "
            f"{e.get('mean_sample', 0):.2f} | "
            f"{e['mean_val_ppl']:.4f} | {e['best_val_ppl']:.4f} | "
            f"{e['worst_val_ppl']:.4f} | {e['n_ok']}/{len(e.get('rounds', []))} | "
            f"{params} |")

    # per-round detail
    for e in board.get("entries", []):
        lines += ["", f"## {e['ai']}", "",
                  "| Round | Seed | val PPL | Quality | Compute | Sample | "
                  "FLOPs x | audit PPL | Verdict |",
                  "|------:|-----:|--------:|--------:|--------:|-------:|"
                  "--------:|----------:|---------|"]
        for r in e.get("rounds", []):
            if r.get("ok"):
                eff = r.get("eff") or {}
                q = S.display_score(r["val_ppl"], e["baseline_val_ppl"])
                sp = S.compute_score(eff.get("flop_ratio"))
                sa = S.sample_score(r.get("ckpt_ppl"))
                lines.append(
                    f"| {r.get('round')} | {r.get('seed')} | {r['val_ppl']:.4f} | "
                    f"{q:.2f} | {sp:.2f} | {sa:.2f} | "
                    f"{eff.get('flop_ratio', float('nan')):.2f}x | "
                    f"{r.get('audit_ppl', float('nan')):.4f} | ok |")
            else:
                lines.append(
                    f"| {r.get('round')} | {r.get('seed')} | - | 0.00 | 0.00 | "
                    f"0.00 | - | - | REJECTED: {r.get('error')} |")

    with open(LEADERBOARD_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return LEADERBOARD_MD


def cmd_render(args):
    board = load_board()
    if not board.get("entries"):
        print("leaderboard.json is empty; score an AI first.")
        return 1
    path = render(board)
    print(f"wrote {path}")
    return 0


def cmd_list(args):
    board = load_board()
    for e in board.get("entries", []):
        print(f"{e['mean_score']:7.2f}  {e['ai']:<20} "
              f"Q {e.get('mean_quality', 0):6.2f}  "
              f"C {e.get('mean_compute', 0):6.2f}  "
              f"E {e.get('mean_sample', 0):6.2f}  "
              f"PPL {e['mean_val_ppl']:.4f}  "
              f"ok {e['n_ok']}/{len(e.get('rounds', []))}")
    return 0


def main():
    ap = argparse.ArgumentParser(description="AI architecture leaderboard")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_new = sub.add_parser("new", help="create round folders for one AI")
    p_new.add_argument("--ai", required=True)
    p_new.add_argument("--rounds", default=str(S.ROUNDS),
                       help="count ('5') or explicit list ('1,2,4,5,6')")
    p_new.set_defaults(func=cmd_new)

    p_score = sub.add_parser("score", help="score all rounds of one AI")
    p_score.add_argument("--ai", required=True)
    p_score.add_argument("--rounds", default=str(S.ROUNDS),
                         help="count ('5') or explicit list ('1,2,4,5,6'). "
                              "Use the list form to drop a round you do not "
                              "trust from the mean.")
    p_score.set_defaults(func=cmd_score)

    p_render = sub.add_parser("render", help="re-render LEADERBOARD.md")
    p_render.set_defaults(func=cmd_render)

    p_list = sub.add_parser("list", help="print the table to the console")
    p_list.set_defaults(func=cmd_list)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main() or 0)
