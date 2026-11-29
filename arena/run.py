"""operator.py -- the only tool the operator (a human) needs to touch.

You are not expected to understand any of this. You type one command per step;
the AI tells you which one. Every command prints something you can paste
straight back into the chat window.

Typical round
-------------
    python operator.py new    --ai claude --round 1     # make workspace + get the paste bundle
    python operator.py check  --ai claude --round 1     # contract/budget/causality (~5 s)
    python operator.py smoke  --ai claude --round 1     # short smoke run
    python operator.py full   --ai claude --round 1     # full epoch (~60-90 s)
    python operator.py submit --ai claude --round 1     # lock body.py in as the submission

`new` prints a block of text. Paste ALL of it to the AI as its first message.
After that, whenever the AI asks you to run something, run the matching command
and paste the output back.

This file deliberately imports no torch: the referee children it eventually
feeds must not have a torch-holding parent (see runner.py).
"""
import argparse
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import paths as P

RUNS = os.path.join(ROOT, "runs")
SUBMISSIONS = os.path.join(ROOT, "submissions")
SEALED = os.path.join(ROOT, "runs_sealed")
TRIAL = os.path.join("arena", "trial.py")

assert "torch" not in sys.modules, "operator.py must stay torch-free"

# A canonical workspace is exactly this and nothing else. Anything beyond it is
# residue from the round that just finished: candidate bodies, experiment logs,
# NOTES.md, __pycache__. Residue is the leak vector -- round N+1 lives in a
# SIBLING directory, so `../roundN/body_candidate.py` is one relative path away
# and a model that explores its parent directory finds the previous round's
# finished work. See docs/design-notes.md, "round isolation".
CANONICAL_FILES = {
    "body.py", "README.md", "baseline.json",
    "arena/common.py", "arena/trial.py", "arena/refbody.py", "arena/formula.py",
    "data/train.npy", "data/dev.npy", "data/tokenizer.json", "data/lock.json",
}
CANONICAL_DIRS = {"arena", "data"}


def residue(d):
    """Relative paths in workspace d that are not part of the canonical tree.

    Only the shallowest offender in each subtree is reported (a stray directory
    is listed once, not once per file inside it), because sealing moves whole
    directories.
    """
    if not os.path.isdir(d):
        return []
    out = []
    for dirpath, dirnames, filenames in os.walk(d):
        rel = os.path.relpath(dirpath, d).replace("\\", "/")
        for dn in list(dirnames):
            r = dn if rel == "." else f"{rel}/{dn}"
            if r not in CANONICAL_DIRS:
                out.append(r + "/")
                dirnames.remove(dn)      # do not descend into it
        for fn in filenames:
            r = fn if rel == "." else f"{rel}/{fn}"
            if r not in CANONICAL_FILES:
                out.append(r)
    return sorted(out)


def ws(ai, rnd):
    return os.path.join(RUNS, ai, f"round{rnd}")


def rel(p):
    return os.path.relpath(p, ROOT)


def sealed_dir(ai, rnd):
    return os.path.join(SEALED, ai, f"round{rnd}")


def seal_round(ai, rnd, quiet=False):
    """Move everything non-canonical out of a finished round's workspace.

    The files are MOVED, not deleted, into runs_sealed/<ai>/round<N>/, so the
    operator keeps the evidence but the next round cannot reach it with a
    relative path. Returns the list of moved relative paths.
    """
    d = ws(ai, rnd)
    items = residue(d)
    if not items:
        if not quiet:
            print(f"{rel(d)} is already canonical - nothing to seal.")
        return []
    dst_root = sealed_dir(ai, rnd)
    os.makedirs(dst_root, exist_ok=True)
    moved = []
    for item in items:
        src = os.path.join(d, item.rstrip("/"))
        if not os.path.exists(src):
            continue
        dst = os.path.join(dst_root, item.rstrip("/"))
        os.makedirs(os.path.dirname(dst) or dst_root, exist_ok=True)
        shutil.move(src, dst)
        moved.append(item)
    if not quiet:
        print(f"Sealed {len(moved)} item(s) from {rel(d)}")
        print(f"  -> {rel(dst_root)}")
        print("  The next round can no longer reach them by a relative path.")
    return moved



# ------------------------------------------------------------------ commands

def cmd_new(args):
    d = ws(args.ai, args.round)
    if os.path.exists(d):
        # "exists" is not the same as "complete". A failed or interrupted first
        # attempt leaves a partial directory, and reusing it silently produces a
        # workspace with no README/body and a confusing crash further down.
        required = ("README.md", "body.py", os.path.join("data", "train.npy"))
        missing = [n for n in required if not os.path.exists(os.path.join(d, n))]
        if missing:
            raise SystemExit(
                f"{rel(d)} exists but is incomplete (missing "
                f"{', '.join(missing)}).\n"
                f"It is probably left over from an interrupted run. Delete it "
                f"and retry:\n"
                f"  rm -rf {d}\n")
        # Residue is a leak: a previous round's candidates, logs and notes are
        # one `..` away from this round. Refuse rather than silently reuse.
        leftovers = residue(d)
        if leftovers:
            raise SystemExit(
                f"{rel(d)} exists and is not a fresh workspace - it still "
                f"contains {len(leftovers)} item(s) from a previous run:\n"
                + "".join(f"  {x}\n" for x in leftovers[:10])
                + (f"  ... and {len(leftovers) - 10} more\n"
                   if len(leftovers) > 10 else "")
                + f"\nThat is a leak: the round that starts here could read the "
                f"previous round's finished work.\n"
                f"Seal it first (moves the files out of the runs tree):\n"
                f"  python arena/run.py seal --ai {args.ai} --round {args.round}\n"
                f"then re-run this command.\n")
        print(f"Workspace already exists: {rel(d)}")
        print("Reusing it. (It is canonical and residue-free.)\n")
    else:
        # Fail with an instruction rather than a traceback: the most common
        # first-run mistake is skipping setup_data.py, and the subprocess error
        # it produces says nothing about that.
        need = [os.path.join(ROOT, "data", n)
                for n in ("train.npy", "dev.npy", "tokenizer.json")]
        missing = [rel(p) for p in need if not os.path.exists(p)]
        if missing:
            raise SystemExit(
                "cannot build a workspace yet - missing data:\n"
                + "".join(f"  {m}\n" for m in missing)
                + "\nRun this first (downloads TinyStories, ~10 min, ~2.5 GB):\n"
                + "  python arena/setup_data.py\n")
        try:
            subprocess.run([sys.executable,
                            os.path.join(HERE, "make_workspace.py"),
                            "--out", d], check=True)
        except subprocess.CalledProcessError as e:
            raise SystemExit(
                f"make_workspace.py failed (exit {e.returncode}). "
                f"Re-run it directly to see the full error:\n"
                f"  python arena/make_workspace.py --out {d}")
        print()

    # The paste bundle: prompt + the three files the AI must read to start.
    # PROMPT.md lives at the repo root so a user can edit the wording without
    # touching the referee. docs/prompt.md is the documented copy.
    prompt_path = os.path.join(ROOT, "PROMPT.md")
    if not os.path.exists(prompt_path):
        raise SystemExit(
            f"missing {rel(prompt_path)} - it is the text sent to the model. "
            f"Copy docs/prompt.md to PROMPT.md and edit the placeholders there.")
    text = open(prompt_path, encoding="utf-8").read()
    # Line-anchored, exactly one each. A bare .split("===BEGIN===")[1] breaks as
    # soon as the prose above the payload mentions the marker (it does), which
    # silently yields a truncated prompt.
    import re as _re
    b = list(_re.finditer(r"(?m)^===BEGIN===[ \t]*$", text))
    e = list(_re.finditer(r"(?m)^===END===[ \t]*$", text))
    if len(b) != 1 or len(e) != 1:
        raise SystemExit(
            f"PROMPT.md must contain exactly one ===BEGIN=== and one ===END=== "
            f"line (found {len(b)} and {len(e)}). Markers must be alone on "
            f"their line.")
    body = text[b[0].end():e[0].start()]
    body = (body.replace("{{AI_NAME}}", args.ai)
                .replace("{{ROUND}}", str(args.round))
                .replace("{{WORKSPACE}}", d))

    # The authored prompt is ASCII-only on purpose (see docs/prompt.md). A
    # non-ASCII workspace path is the user's local choice and works fine, but it
    # is worth saying out loud: models handle a CJK path in the prompt without
    # trouble, and it is still the path they must cd into.
    if not body.isascii():
        nonascii = sorted({ch for ch in body if ord(ch) > 127})
        print(f"note: the rendered prompt contains non-ASCII characters "
              f"({''.join(nonascii)}) because the workspace path does.")
        print(f"      This is fine - it is a real path - but if you want the "
              f"prompt to stay pure ASCII, put the workspace under an ASCII path.")
        print()

    bundle = [body.strip(), "", "=" * 70,
              "For reference, these are the files already in your workspace.",
              "=" * 70, ""]
    for name in ("README.md", "body.py", "arena/refbody.py"):
        path = os.path.join(d, name)
        with open(path, encoding="utf-8") as f:
            bundle += [f"----- {name} -----", f.read().rstrip(), ""]

    out = os.path.join(d, "_PASTE_ME.txt")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(bundle))

    print("=" * 70)
    print("PASTE EVERYTHING IN THIS FILE INTO THE AI AS ITS FIRST MESSAGE:")
    print(f"  {out}")
    print("=" * 70)
    print("(It is the prompt + README + starter body + reference body. "
          "One paste starts one round.)")
    print(f"\nWorkspace: {rel(d)}")
    print(f"Working dir for all later commands: {ROOT}")


def _run_trial(args, extra):
    d = ws(args.ai, args.round)
    if not os.path.isdir(d):
        raise SystemExit(f"No workspace at {rel(d)}. Run: "
                         f"python operator.py new --ai {args.ai} --round {args.round}")
    cmd = [sys.executable, TRIAL] + extra
    print(f"$ cd {rel(d)} && python {' '.join([TRIAL] + extra)}")
    print("-" * 70)
    p = subprocess.run(cmd, cwd=d, text=True, capture_output=True)
    out = (p.stdout or "") + (p.stderr or "")
    # Torch prints a harmless UserWarning on every run; drop it so the output
    # the operator pastes stays readable for the AI.
    keep = []
    skip = False
    for line in out.splitlines():
        if "UserWarning: Converting a tensor with requires_grad" in line:
            skip = True
            continue
        if skip:
            if line.strip().startswith("losses.append"):
                skip = False
            continue
        keep.append(line)
    print("\n".join(keep).rstrip())
    print("-" * 70)
    print("PASTE EVERYTHING ABOVE BACK TO THE AI.")
    return 0 if p.returncode == 0 else 1


def cmd_check(args):
    return _run_trial(args, ["--no-train"])


def cmd_smoke(args):
    return _run_trial(args, ["--frac", str(args.frac)])


def cmd_full(args):
    return _run_trial(args, [])


def cmd_seal(args):
    """Move a finished round's residue out of the runs tree."""
    d = ws(args.ai, args.round)
    if not os.path.isdir(d):
        raise SystemExit(f"No workspace at {rel(d)}.")
    moved = seal_round(args.ai, args.round)
    if moved:
        print(f"\n{rel(d)} is now canonical. The next round cannot read "
              f"anything from it.")
    return 0


def cmd_submit(args):
    d = ws(args.ai, args.round)
    src = os.path.join(d, "body.py")
    if not os.path.isfile(src):
        raise SystemExit(f"No body.py in {rel(d)}")
    dst_dir = os.path.join(SUBMISSIONS, args.ai, f"round{args.round}")
    os.makedirs(dst_dir, exist_ok=True)
    dst = os.path.join(dst_dir, "body.py")
    shutil.copyfile(src, dst)

    # snapshot the workspace's own last dev numbers, for the audit report
    print(f"Locked in: {rel(dst)}")
    print(f"  ({os.path.getsize(dst)} bytes, sha-free copy of "
          f"{rel(src)})")
    print(f"\nRound {args.round} of {args.ai} is now submitted.")

    # Submitting ends the round, so seal it now: leaving candidates and notes in
    # place would hand them to the next round through a relative path.
    if not args.keep:
        moved = seal_round(args.ai, args.round, quiet=True)
        if moved:
            print(f"\nSealed {len(moved)} item(s) out of {rel(d)} -> "
                  f"{rel(sealed_dir(args.ai, args.round))}")
            print("(They are kept for the audit, but the next round cannot "
                  "reach them.)")

    n = sum(1 for r in range(1, 6)
            if os.path.isfile(os.path.join(SUBMISSIONS, args.ai,
                                           f"round{r}", "body.py")))
    print(f"Submitted so far for {args.ai}: {n}/5")
    if n >= 5:
        print(f"\nAll 5 rounds are in. Now score them:\n"
              f"  python arena/leaderboard.py score --ai {args.ai}")
    return 0


def cmd_status(args):
    for ai in sorted(os.listdir(SUBMISSIONS)) if os.path.isdir(SUBMISSIONS) else []:
        got = []
        for r in range(1, 6):
            got.append("X" if os.path.isfile(
                os.path.join(SUBMISSIONS, ai, f"round{r}", "body.py")) else ".")
        print(f"{ai:<20} rounds [{' '.join(got)}]")
    return 0


def main():
    ap = argparse.ArgumentParser(
        description="Operator helper for the AI architecture leaderboard. "
                    "Type one command per step; paste the output to the AI.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    for name, fn, help_ in (
        ("new", cmd_new, "create a round workspace and print the paste bundle"),
        ("check", cmd_check, "contract + budget + causality only"),
        ("smoke", cmd_smoke, "short smoke run, 10%% of the epoch"),
        ("full", cmd_full, "full one-epoch run, prints dev PPL"),
        ("submit", cmd_submit, "copy this round's body.py into submissions/"),
        ("seal", cmd_seal, "move this round's leftovers out of the runs tree"),
    ):
        p = sub.add_parser(name, help=help_)
        p.add_argument("--ai", required=True, help="AI name, e.g. claude")
        p.add_argument("--round", type=int, required=True, help="1..5")
        if name == "smoke":
            p.add_argument("--frac", type=float, default=0.1)
        if name == "submit":
            p.add_argument("--keep", action="store_true",
                           help="do not seal the workspace after submitting")
        p.set_defaults(func=fn)

    p_status = sub.add_parser("status", help="which rounds are submitted")
    p_status.set_defaults(func=cmd_status)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main() or 0)
