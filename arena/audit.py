"""audit.py -- per-AI audit report, the evidence behind a leaderboard row.

Answers the question a reader will actually ask: "why should I believe this
number?" For each round it shows the referee's raw verdict (parameters, step
count, hidden-val PPL, audit-set PPL, causality residual,
fingerprint), plus the dev-vs-val gap as an overfitting signal.

The dev PPL comes from the AI's own workspace snapshot, which is NOT trusted for
scoring -- it is reported only to show whether the AI's self-measurement matched
what the referee measured. A large gap means the AI was fooling itself; a
near-zero gap means dev was an honest proxy.

    python arena/audit.py --ai claude            # one report
    python arena/audit.py --all                  # every AI with submissions
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import paths as P
import score as S

SUBMISSIONS = os.path.join(ROOT, "submissions")
AUDITS = os.path.join(ROOT, "audits")

assert "torch" not in sys.modules, "audit.py must stay torch-free"


def load_board():
    path = os.path.join(ROOT, "leaderboard.json")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def entry_for(board, ai):
    for e in (board or {}).get("entries", []):
        if e["ai"] == ai:
            return e
    return None


def build_report(ai, entry, baseline):
    base_ppl = baseline["val_ppl_mean"]
    # Adopt the measured reference checkpoint PPL so the per-round sample score
    # in this report is the same number the leaderboard computed. Without this the
    # report silently falls back to formula.py's built-in default and disagrees
    # with the board.
    S.F.set_reference(baseline)
    L = [f"# Audit report — {ai}", ""]
    L += [
        f"Generated {__import__('time').strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## Verdict",
        "",
        "| | |",
        "|---|---|",
        f"| Score | **{entry['mean_score']:.2f}** |",
        f"| Quality (val PPL axis) | {entry.get('mean_quality', 0):.2f} |",
        f"| Compute (FLOPs axis) | {entry.get('mean_compute', 0):.2f} |",
        f"| Sample efficiency | {entry.get('mean_sample', 0):.2f} |",
        f"| Mean hidden-val PPL | {entry['mean_val_ppl']:.4f} |",
        f"| Baseline PPL (reference Transformer) | {base_ppl:.4f} |",
        f"| Rounds accepted | {entry['n_ok']} / {S.ROUNDS} |",
        f"| Best / worst round | {entry['best_val_ppl']:.4f} / "
        f"{entry['worst_val_ppl']:.4f} |",
        "",
        "Score = 0.70 × quality + 0.15 × compute + 0.15 × sample efficiency. "
        "The reference Transformer scores exactly 100.00 on all three axes by "
        "construction. Quality is 100 × baseline PPL ÷ mean hidden-val PPL; "
        "compute is 100 ÷ (body FLOPs/token ÷ reference FLOPs/token), capped at "
        "150; sample efficiency is 100 × reference dev PPL ÷ body dev PPL at 5% "
        "of the epoch, capped at 150. A rejected round is charged the worst value "
        f"on every axis (PPL {S.FAIL_PPL:.0f}, compute 0, sample 0), so crashing is "
        "never better than submitting something weak.",
        "",
        "## Per-round evidence",
        "",
        "| Round | Seed | val PPL | Quality | FLOPs x | Sample | audit PPL | "
        "Params | Steps | Causality | Fingerprint |",
        "|------:|-----:|--------:|--------:|--------:|-------:|----------:|"
        "-------:|------:|----------:|-------------|",
    ]
    for r in entry["rounds"]:
        if not r.get("ok"):
            L.append(f"| {r.get('round')} | {r.get('seed')} | — | 0.00 | — | — | "
                     f"— | — | — | — | REJECTED: `{r.get('error')}` |")
            continue
        eff = r.get("eff") or {}
        L.append(
            f"| {r.get('round')} | {r.get('seed')} | {r['val_ppl']:.4f} | "
            f"{S.display_score(r['val_ppl'], base_ppl):.2f} | "
            f"{eff.get('flop_ratio', float('nan')):.2f}x | "
            f"{S.sample_score(r.get('ckpt_ppl')):.2f} | "
            f"{r.get('audit_ppl', float('nan')):.4f} | {r.get('params'):,} | "
            f"{r.get('steps', '?')} | "
            f"{r.get('causality_rel', 0):.2e} | `{r.get('fingerprint', '?')}` |")

    # rejections, spelled out
    bad = [r for r in entry["rounds"] if not r.get("ok")]
    if bad:
        L += ["", "### Rejections", ""]
        for r in bad:
            L += [f"* **Round {r.get('round')}** — `{r.get('error')}`: "
                  f"{str(r.get('detail', ''))[:300]}"]

    # dev vs val honesty check
    L += ["", "## Was dev an honest proxy?", "",
          "The AI tuned against `data/dev.npy` (200k tokens, public). The score "
          "comes from the hidden validation set (200k tokens, never visible). "
          "Both are disjoint story-level slices of the same pool, so the two "
          "numbers should track each other. A large gap means the AI's own "
          "measurements were not trustworthy — not that the score is wrong.",
          ""]
    rows = 0
    for r in entry["rounds"]:
        if not r.get("ok"):
            continue
        dev = r.get("dev_ppl")
        if dev is None:
            continue
        gap = r["val_ppl"] - dev
        rel = 100.0 * gap / dev
        L.append(f"* Round {r.get('round')}: dev {dev:.4f} → val "
                 f"{r['val_ppl']:.4f} ({gap:+.4f}, {rel:+.1f}%)")
        rows += 1
    if rows == 0:
        L.append("* No dev PPL was recorded for the accepted rounds. The AI did "
                 "not report one, so the dev-vs-val gap cannot be checked. This "
                 "does not affect the score: the score is measured entirely by "
                 "the referee on the hidden set.")

    # audit-set robustness
    audits = [r["audit_ppl"] for r in entry["rounds"] if r.get("ok")]
    if audits:
        L += ["", "## Robustness on a second held-out slice", "",
              "`holdout/audit.npy` is a *different* 200k-token hidden slice, "
              "never used for scoring. It exists to catch a body that was "
              "overfitted to one particular slice of the data rather than "
              "learning the language.", "",
              f"* audit PPL mean {sum(audits)/len(audits):.4f} "
              f"(min {min(audits):.4f}, max {max(audits):.4f})"]

    L += ["", "## Anti-cheat checks that ran on every round", "",
          "* Static AST audit before import (no file/network/pretrained access).",
          "* Runtime audit hook: writes outside the sandbox, network, "
          "subprocesses refused.",
          "* Deep parameter counting (catches tensors hidden in `__dict__`, "
          "closures, numpy object arrays).",
          "* Causality probe **before and after** training: rewriting the tail of "
          "the context must leave the earlier logits bit-identical. A body that "
          "shifts `h` to read the next token is rejected.",
          "* Non-finite loss / gradient / logit rejection. No submission is "
          "rejected for being expensive to execute: the arithmetic it spends is "
          "priced in FLOPs per token, which is deterministic.",
          ""]
    return "\n".join(L) + "\n"


def write_report(ai):
    board = load_board()
    entry = entry_for(board, ai)
    if entry is None:
        print(f"{ai}: no scored entry in leaderboard.json. "
              f"Run: python arena/leaderboard.py score --ai {ai}")
        return None
    baseline = P.load_baseline()
    os.makedirs(AUDITS, exist_ok=True)
    text = build_report(ai, entry, baseline)
    path = os.path.join(AUDITS, f"{ai}.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"wrote {path}")
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ai")
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()

    if args.all:
        board = load_board()
        if not board:
            raise SystemExit("leaderboard.json missing; score someone first")
        for e in board["entries"]:
            write_report(e["ai"])
        return 0
    if not args.ai:
        raise SystemExit("pass --ai NAME or --all")
    write_report(args.ai)
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
