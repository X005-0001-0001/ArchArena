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
TRIAL = os.path.join("arena", "trial.py")

assert "torch" not in sys.modules, "operator.py must stay torch-free"


def ws(ai, rnd):
    return os.path.join(RUNS, ai, f"round{rnd}")


def rel(p):
    return os.path.relpath(p, ROOT)


# ------------------------------------------------------------------ commands

def cmd_new(args):
    d = ws(args.ai, args.round)
    if os.path.exists(d):
        print(f"Workspace already exists: {rel(d)}")
        print("Reusing it. (Nothing was overwritten.)\n")
    else:
        subprocess.run([sys.executable,
                        os.path.join(HERE, "make_workspace.py"),
                        "--out", d], check=True)
        print()

    # The paste bundle: prompt + the three files the AI must read to start.
    prompt_path = os.path.join(ROOT, "PROMPT.md")
    text = open(prompt_path, encoding="utf-8").read()
    body = text.split("===BEGIN===")[1].split("===END===")[0]
    body = body.replace("{{AI_NAME}}", args.ai).replace("{{ROUND}}", str(args.round))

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
        ("smoke", cmd_smoke, "short smoke run, 10% of the epoch"),
        ("full", cmd_full, "full one-epoch run, prints dev PPL"),
        ("submit", cmd_submit, "copy this round's body.py into submissions/"),
    ):
        p = sub.add_parser(name, help=help_)
        p.add_argument("--ai", required=True, help="AI name, e.g. claude")
        p.add_argument("--round", type=int, required=True, help="1..5")
        if name == "smoke":
            p.add_argument("--frac", type=float, default=0.1)
        p.set_defaults(func=fn)

    p_status = sub.add_parser("status", help="which rounds are submitted")
    p_status.set_defaults(func=cmd_status)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main() or 0)
