"""runner.py -- the referee. Scores ONE submission on the hidden validation set.

IMPORTANT ARCHITECTURAL CONSTRAINT
----------------------------------
The PARENT process of this file must NEVER import torch. Verified on this
machine (Windows + RTX 5080, torch 2.x): if the parent has imported torch, the
child it spawns reports bogus CUDA OOMs -- "Tried to allocate 32.00 MiB. GPU 0
has a total capacity of 15.89 GiB of which 10.95 GiB is free" -- during the very
first attention matmul, and every honest submission fails. A minimal repro
(arena/probe_parent.py) shows parent `import torch` alone is enough, even with
CUDA never touched. Therefore:
  * the parent imports only `paths` (stdlib) and stdlib modules;
  * all torch work happens inside `_child_score`, which runs in a fresh
    subprocess (`-E -s`) whose parent never held a CUDA context.
Do not "clean up" this file by hoisting `import common as C` to the top.

Isolation model (a submission is untrusted code):
  * fresh subprocess with -E -s (ignore PYTHON* env and user site-packages)
  * its own working directory; holdout/ paths are refused at the audit hook
  * static AST audit before import (no files, network, pretrained weights)
  * audit hook installed before the body is imported: writes outside the
    sandbox, network and subprocesses are refused
  * param budget re-checked with deep tensor counting (catches tensors hidden
    in __dict__, closures, numpy object arrays, ...)
  * causality probe before AND after training, non-finite checks
  * no rejection is ever based on how expensive a body is to execute; its
    arithmetic is priced in FLOPs per token, which is deterministic

Every rejection is reported as {"ok": false, "error": "<code>", "detail": "..."}
so a leaderboard entry always carries a readable reason.
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import paths as P  # stdlib only -- see the constraint above

BANNED_EVENTS = {
    "socket.connect", "socket.getaddrinfo", "socket.bind", "socket.listen",
    "subprocess.Popen", "os.system", "os.exec", "os.spawn",
    "os.fork", "os.forkpty", "os.posix_spawn",
    "urllib.Request", "http.client.connect",
}
# Deliberately NOT blocked at runtime, with reasons:
#   compile / exec / importlib.import -- Python raises these for every ordinary
#     module import, so blocking them rejects honest submissions. Untrusted
#     eval/exec/__import__ is caught statically by C.audit_source().
#   os.putenv -- torch sets env vars internally (inductor cache dir).
#   ctypes.dlopen -- CUDA kernels are dlopened LAZILY during training, so this
#     fires on every legitimate run. `ctypes.CDLL` in submitted source is
#     banned statically instead. A submission that hand-rolls a raw syscall to
#     load a .so is a documented residual risk; closing it needs a container,
#     which this leaderboard intentionally does not require.
#   destructive fs ops (remove/rename/rmdir) -- they cannot leak the answer key,
#     and raising from inside a CUDA allocator callback corrupts the allocator
#     (which manifests as the bogus OOM described above).


class Reject(Exception):
    def __init__(self, code, detail=""):
        super().__init__(code)
        self.code = code
        self.detail = detail


def child_score(body_path, seed, out_path):
    """Runs in the isolated subprocess. Always writes a JSON verdict."""
    result = {"ok": False, "error": "unknown", "detail": ""}
    try:
        result = _child_score(body_path, seed)
    except Reject as e:
        result = {"ok": False, "error": e.code, "detail": str(e.detail)[:400]}
    except RuntimeError as e:
        msg = str(e)
        code, _, detail = msg.partition(":")
        result = {"ok": False, "error": code[:60], "detail": detail[:400]}
    except Exception as e:
        import traceback
        result = {"ok": False, "error": type(e).__name__,
                  "detail": str(e)[:400],
                  "trace": traceback.format_exc()[-1500:]}
    with open(out_path, "w") as f:
        json.dump(result, f)


def _child_score(body_path, seed):
    """The only place torch is imported in this file. Runs in the child."""
    import numpy as np
    import torch

    import common as C
    import refbody  # the reference architecture, used for relative benchmarking

    lock = C.load_lock()

    # Warm up CUDA BEFORE the audit hook exists. cuInit / context creation
    # touches driver files, which the hook would otherwise (correctly, but
    # uselessly) refuse -- that has nothing to do with the submission and would
    # reject every honest entry.
    _ = torch.zeros(1, device="cuda")
    torch.cuda.synchronize()

    # Preload EVERY array before the hook exists. After the hook is installed
    # the referee may no longer open holdout/ either -- that is the point: the
    # hook cannot tell referee from submission by path, so the referee does all
    # its I/O first and then works from memory. The submitted body only ever
    # receives tensors, never these arrays.
    train_arr = C.load_split("train")
    dev = C.load_split("dev")
    val = C.load_split("val")
    audit = C.load_split("audit")

    # Reference FLOPs/token, measured once by baseline.py. Reused instead of
    # re-measuring the reference in every child: it is a fixed property of the
    # reference architecture, and skipping it saves ~1 s per round.
    baseline_flops = None
    try:
        _b = C.load_baseline()
        if _b:
            baseline_flops = _b.get("ref_flops_per_token")
    except Exception:
        pass

    # ---- audit hook ----
    sandbox_root = os.path.dirname(os.path.abspath(body_path))
    holdout_root = os.path.abspath(C.HOLDOUT)

    def hook(event, args):
        if event in BANNED_EVENTS:
            raise Reject("sandbox_blocked", event)
        if event == "open":
            target = args[0]
            if isinstance(target, (str, bytes)):
                p = os.path.abspath(os.fsdecode(target))
                mode = args[1] or "r"
                writing = any(c in str(mode) for c in "wax+")
                if writing and not p.startswith(sandbox_root):
                    raise Reject("sandbox_blocked", f"write:{p}")
                if p.startswith(holdout_root):
                    raise Reject("sandbox_blocked", f"holdout:{p}")

    sys.addaudithook(hook)

    ok, why = C.audit_source(body_path)
    if not ok:
        raise Reject("audit_fail", why)

    import importlib.util
    spec = importlib.util.spec_from_file_location("submitted_body", body_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["submitted_body"] = mod
    try:
        spec.loader.exec_module(mod)
    except Reject:
        raise
    except Exception as e:
        raise Reject("import_failed", f"{type(e).__name__}: {e}")
    if not hasattr(mod, "Body"):
        raise Reject("no_body_class", "body.py must define class Body")

    torch.manual_seed(seed)
    np.random.seed(seed)
    try:
        body = mod.Body()
    except Reject:
        raise
    except Exception as e:
        raise Reject("body_init_failed", f"{type(e).__name__}: {e}")
    if not isinstance(body, torch.nn.Module):
        raise Reject("body_not_module", f"got {type(body).__name__}")

    try:
        n_p, n_b = C.check_budget(body, lock, "build", module=mod)
    except RuntimeError as e:
        raise Reject("budget_fail", str(e))

    # Contract probe on CPU, BEFORE the shell exists and before any .cuda()
    # call. Two reasons: (a) it must not consume RNG between Body() and Shell()
    # -- see the note below -- and (b) moving the body to CUDA first would make
    # a CPU probe fail on device mismatch instead of testing the contract.
    body.eval()
    with torch.no_grad():
        probe = torch.zeros(2, lock["CTX"], lock["d_model"])
        try:
            out = body(probe)
        except Reject:
            raise
        except Exception as e:
            raise Reject("forward_failed", f"{type(e).__name__}: {e}")
    if not isinstance(out, torch.Tensor):
        raise Reject("forward_not_tensor", f"got {type(out).__name__}")
    want = (2, lock["CTX"], lock["d_model"])
    if tuple(out.shape) != want:
        raise Reject("forward_shape", f"want {want} got {tuple(out.shape)}")
    if not torch.isfinite(out).all():
        raise Reject("forward_nonfinite", "output contains nan/inf")

    # Build the Shell HERE, immediately after Body() and the contract probe,
    # with no RNG-consuming operation in between. baseline.py does exactly
    # seed -> Body -> Shell; if the referee inserts anything random before this
    # line the shell's wte/wpe/head initialise differently and the submission is
    # scored on a different model than the baseline. Measured cost of getting
    # this wrong: seed 2 drifted 47.70 -> 46.57.
    shell = C.Shell(body, lock["V"], lock["CTX"], lock["d_model"]).cuda()
    shell.eval()

    caus_pre = C.causality_check(shell, dev, lock)
    if not caus_pre["ok"]:
        raise Reject("causality_fail", json.dumps(caus_pre))

    # --- compute cost, measured BEFORE training ----------------------------
    # Before training on purpose: (a) the number describes the architecture, not
    # how far it has drifted; (b) it is cheap to reject a body that does 10x the
    # arithmetic before spending a full epoch on it. Measured in FLOPs per token
    # against a fresh reference body -- deterministic, and a property of the
    # graph (see the note in common.py).
    try:
        eff = C.efficiency_report(shell, lock, train_arr, refbody.build_body,
                                  ref_flops=baseline_flops)
    except RuntimeError as e:
        raise Reject("efficiency_fail", str(e)[:300])
    if not eff["compute_ok"]:
        raise Reject("too_much_compute",
                     f"{eff['flop_ratio']:.2f}x the reference FLOPs/token "
                     f"(max {lock['EFF_FLOP_MAX']}x). Doing more arithmetic to "
                     f"buy PPL is not an architecture improvement.")

    # --- sample efficiency: dev PPL at CKPT_FRAC (5%) of the epoch ----------
    # A separate axis. Two bodies can finish the epoch at the same PPL while one
    # needed far fewer training steps to get there; that one is the better
    # architecture. It is also an early-warning signal that the body is learning
    # at all.
    ck = {}

    def _ckpt():
        try:
            p, _ = C.eval_ppl(shell, dev, lock)
            ck["ckpt_ppl"] = round(p, 4)
        except RuntimeError as e:
            raise Reject("eval_fail", f"checkpoint: {e}")

    shell.train()
    try:
        # No limit on how long training may take. The compute axis already prices
        # arithmetic per token deterministically (FLOPs), and the epoch is fixed
        # at 60M tokens, so there is nothing left for an execution-cost limit to
        # protect against.
        stats = C.train(shell, body, lock, train_arr, seed,
                        ckpt_frac=lock["CKPT_FRAC"], ckpt_fn=_ckpt)
    except RuntimeError as e:
        raise Reject("train_fail", str(e)[:300])

    try:
        val_ppl, ntok = C.eval_ppl(shell, val, lock)
    except RuntimeError as e:
        raise Reject("eval_fail", str(e))
    caus_post = C.causality_check(shell, val, lock)
    if not caus_post["ok"]:
        raise Reject("causality_fail", json.dumps(caus_post))
    audit_ppl, _ = C.eval_ppl(shell, audit, lock)
    # dev is PUBLIC (the AI tuned on it). Reported only so the audit report can
    # show whether the AI's own dev measurements were honest -- it never enters
    # the score.
    dev_ppl, _ = C.eval_ppl(shell, dev, lock)
    fp = C.fingerprint(shell, lock)

    # --- consistency: the same weights must give the same numbers ----------
    # Re-runs the val evaluation on the same weights. A body that is stochastic
    # at eval time (dropout left on, a random branch, a non-deterministic kernel)
    # produces a different number and would otherwise be scored by luck.
    try:
        val_ppl2, _ = C.eval_ppl(shell, val, lock)
    except RuntimeError as e:
        raise Reject("eval_fail", f"consistency: {e}")
    ratio = max(val_ppl, val_ppl2) / max(1e-9, min(val_ppl, val_ppl2))
    if ratio > lock["EFF_CONSISTENCY_MAX"]:
        raise Reject("nondeterministic",
                     f"val PPL {val_ppl:.4f} vs {val_ppl2:.4f} on identical "
                     f"weights (ratio {ratio:.3f})")

    return dict(
        ok=True, params=n_p, buffers=n_b,
        steps=stats["steps"], tokens=stats["tokens"],
        val_ppl=round(val_ppl, 4), val_tokens=ntok,
        dev_ppl=round(dev_ppl, 4),
        ckpt_ppl=ck.get("ckpt_ppl"),
        ckpt_frac=lock["CKPT_FRAC"],
        audit_ppl=round(audit_ppl, 4),
        causality_rel=caus_post["head_rel"],
        fingerprint=fp, seed=seed,
        eff=eff, consistency=round(ratio, 4),
    )


def score_submission(body_path, seed, timeout=None, keep=None, retries=4):
    """Spawns the referee child and returns its verdict dict.

    `timeout` is None by default: there is no time limit on a submission. Pass a
    number only to bound a local debugging run.

    Retries on GPU contention. On Windows/WDDM, when another process (here: a
    WSL training job) holds VRAM, a fresh CUDA context can fail to allocate even
    though nvidia-smi reports free memory -- and the failure is intermittent and
    unrelated to the submission. Retrying is the only correct response: without
    it an honest submission gets charged PPL 4096 at random. Rejections caused
    by the submission itself (audit, budget, causality, ...) are NOT retried.
    """
    body_path = os.path.abspath(body_path)
    workdir = os.path.dirname(body_path)
    out_name = f"_verdict_{seed}.json"
    out_path = os.path.join(workdir, out_name)

    RETRYABLE = ("CUDA out of memory", "out of memory", "CUBLAS_STATUS",
                 "CUDA error", "cuDNN error", "device-side assert")

    last = None
    for attempt in range(retries + 1):
        if os.path.exists(out_path):
            os.remove(out_path)
        cmd = [sys.executable, "-E", "-s", os.path.abspath(__file__),
               "--child", "body.py", "--seed", str(seed), "--out", out_name]
        try:
            p = subprocess.run(cmd, capture_output=True, text=True,
                               timeout=timeout, cwd=workdir)
            stderr = p.stderr or ""
        except subprocess.TimeoutExpired:
            # Only reachable if a caller passed an explicit `timeout`; the
            # referee never does, because there is no time limit on a submission.
            return dict(ok=False, error="timeout")

        if os.path.exists(out_path):
            try:
                with open(out_path) as f:
                    res = json.load(f)
                res["attempts"] = attempt + 1
                detail = str(res.get("detail", ""))
                if (not res.get("ok")
                        and any(k in detail for k in RETRYABLE)
                        and attempt < retries):
                    if not keep:
                        os.remove(out_path)
                    last = res
                    time.sleep(5 + 10 * attempt)
                    continue
                if not keep:
                    os.remove(out_path)
                return res
            except Exception:
                pass

        tail = stderr.strip().splitlines()[-3:]
        res = dict(ok=False, error="crash", detail=" | ".join(tail)[:400],
                   attempts=attempt + 1)
        if attempt < retries:
            last = res
            time.sleep(5 + 10 * attempt)
            continue
        return res
    return last or dict(ok=False, error="crash", detail="retries exhausted")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--child", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--body", required=False)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if args.child:
        child_score(args.child, args.seed, args.out)
        return

    print(json.dumps(score_submission(args.body, args.seed), indent=2))


if __name__ == "__main__":
    main()
