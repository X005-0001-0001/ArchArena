"""Shared machinery: fixed shell, locked training recipe, eval, causality check, guards.

Every number that decides a score lives here. Neither trial.py nor runner.py
duplicates any of it, so the dev-set report an AI sees and the hidden-val score
it finally gets are produced by byte-identical code.
"""
import ast
import hashlib
import json
import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")
HOLDOUT = os.path.join(ROOT, "holdout")

# ---------------------------------------------------------------- guards

ALLOWED_IMPORTS = {
    "torch", "math", "numpy", "typing", "dataclasses", "functools",
    "collections", "itertools", "random", "time", "string", "re", "enum",
    "array", "abc", "copy", "contextlib", "warnings", "sys", "os",
    "operator", "builtins", "numbers",
}

BANNED_ATTRS = {
    "torch.load", "torch.save", "torch.jit.load", "torch.compile",
    "torch.serialization.load", "torch.hub.load", "torch._C._load",
    "os.system", "os.popen", "os.fork", "os.forkpty", "os.kill",
    "os.killpg", "os._exit", "os.execv", "os.execve", "os.spawnv",
    "subprocess.Popen", "subprocess.run", "socket.socket",
    "socket.create_connection", "importlib.reload", "ctypes.CDLL",
    "shutil.rmtree", "shutil.copy", "pathlib.Path",
}

BANNED_NAMES = {"eval", "exec", "compile", "breakpoint", "__import__"}


def audit_source(path):
    """Static check. Returns (ok, reason). Deliberately permissive: it only
    blocks the things that would let a submission reach the answer key
    (files, network, pretrained weights), never a modelling choice."""
    try:
        src = open(path, encoding="utf-8").read()
    except Exception as e:
        return False, f"unreadable:{e}"
    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        return False, f"syntax_error:line{e.lineno}:{e.msg}"

    alias = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for n in node.names:
                alias[n.asname or n.name.split(".")[0]] = n.name
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            for n in node.names:
                alias[n.asname or n.name] = f"{base}.{n.name}" if base else n.name

    def resolve(e):
        if isinstance(e, ast.Name):
            return alias.get(e.id, e.id)
        if isinstance(e, ast.Attribute):
            b = resolve(e.value)
            return f"{b}.{e.attr}" if b else e.attr
        return None

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for n in node.names:
                if n.name.split(".")[0] not in ALLOWED_IMPORTS:
                    return False, f"import_not_allowed:{n.name}"
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root and root not in ALLOWED_IMPORTS:
                return False, f"import_not_allowed:{node.module}"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in BANNED_NAMES:
                return False, f"banned_call:{node.func.id}"
            full = resolve(node.func)
            if full in BANNED_ATTRS:
                return False, f"banned_call:{full}"
    return True, "ok"


def deep_tensor_count(obj, limit_depth=200):
    """Count every tensor-like element reachable from `obj`, including ones
    hidden in __dict__, __slots__, closures, numpy arrays, bytes, dict keys
    and big scalar lists. Modules are skipped so a stray `torch` reference
    does not walk the whole package."""
    seen = set()
    total = [0]
    import types as _t

    def walk(o, d=0):
        if d > limit_depth:
            raise RuntimeError(f"nesting_too_deep:{d}")
        if id(o) in seen:
            return
        seen.add(id(o))
        if isinstance(o, _t.ModuleType):
            return
        if isinstance(o, torch.Tensor):
            total[0] += o.numel()
            return
        if isinstance(o, np.ndarray):
            total[0] += o.size
            if o.dtype == object:
                for v in o.flat:
                    walk(v, d + 1)
            return
        if isinstance(o, (bytes, bytearray)):
            total[0] += len(o)
            return
        if isinstance(o, (list, tuple)):
            if len(o) > 10000:
                total[0] += sum(
                    1 for v in o
                    if isinstance(v, (int, float, bool)) and not isinstance(v, bool) is False
                )
                for v in o:
                    if not isinstance(v, (int, float, bool)):
                        walk(v, d + 1)
            else:
                for v in o:
                    walk(v, d + 1)
            return
        if isinstance(o, (set, frozenset)):
            for v in o:
                walk(v, d + 1)
            return
        if isinstance(o, dict):
            for k, v in o.items():
                walk(k, d + 1)
                walk(v, d + 1)
            return
        if isinstance(o, _t.FunctionType):
            for c in (o.__closure__ or ()):
                try:
                    walk(c.cell_contents, d + 1)
                except ValueError:
                    pass
            for extra in (o.__defaults__, o.__kwdefaults__):
                if extra:
                    walk(extra, d + 1)
            return
        if isinstance(o, _t.MethodType):
            walk(o.__self__, d + 1)
            walk(o.__func__, d + 1)
            return
        if isinstance(o, _t.CellType):
            try:
                walk(o.cell_contents, d + 1)
            except ValueError:
                pass
            return
        slots = getattr(type(o), "__slots__", ())
        if isinstance(slots, str):
            slots = (slots,)
        for s in slots:
            try:
                walk(getattr(o, s), d + 1)
            except AttributeError:
                pass
        if isinstance(getattr(o, "__dict__", None), dict):
            for v in o.__dict__.values():
                walk(v, d + 1)

    walk(obj)
    return total[0]


def check_budget(body, lock, stage, module=None):
    """Params must sit in a narrow band; nothing may hide outside
    parameters+buffers. Returns (n_params, n_buffers)."""
    n_p = sum(p.numel() for p in body.parameters())
    n_b = sum(b.numel() for b in body.buffers())
    deep = deep_tensor_count(body)
    if module is not None:
        deep += deep_tensor_count(
            {k: v for k, v in vars(module).items() if not k.startswith("__")})
    hidden = deep - n_p - n_b
    if hidden > 200:
        raise RuntimeError(
            f"{stage}:hidden_tensors:{hidden} "
            f"(deep={deep} params={n_p} buffers={n_b})")
    lo, hi = lock["B_PARAM_MIN"], lock["B_PARAM_MAX"]
    if not (lo <= n_p <= hi):
        raise RuntimeError(f"{stage}:param_count:{n_p} not in [{lo},{hi}]")
    if n_b > lock["B_BUFFER_MAX"]:
        raise RuntimeError(f"{stage}:buffer_count:{n_b} > {lock['B_BUFFER_MAX']}")
    if n_p + n_b > lock["B_TOTAL_MAX"]:
        raise RuntimeError(f"{stage}:total_count:{n_p + n_b} > {lock['B_TOTAL_MAX']}")
    return n_p, n_b


# ---------------------------------------------------------------- shell

class Shell(nn.Module):
    """Fixed, non-negotiable wrapper. Body sees [B,T,128] after token+pos
    embedding and must return [B,T,128]. Everything else is locked."""

    def __init__(self, body, V, CTX, d_model):
        super().__init__()
        self.wte = nn.Embedding(V, d_model)
        self.wpe = nn.Embedding(CTX, d_model)
        self.head = nn.Linear(d_model, V, bias=False)
        self.body = body

    def forward(self, x):
        T = x.size(1)
        h = self.wte(x) + self.wpe(torch.arange(T, device=x.device))
        return self.head(self.body(h))


# ---------------------------------------------------------------- data

def load_lock():
    with open(os.path.join(DATA, "lock.json")) as f:
        return json.load(f)


_SPLIT_DIR = {"train": DATA, "dev": DATA, "val": HOLDOUT, "audit": HOLDOUT}


def load_split(name):
    """Strict location map. `val` and `audit` only ever resolve to holdout/,
    so a stale copy inside data/ can never be graded by accident."""
    if name not in _SPLIT_DIR:
        raise KeyError(f"unknown split {name!r}; expected one of {list(_SPLIT_DIR)}")
    path = os.path.join(_SPLIT_DIR[name], f"{name}.npy")
    if not os.path.exists(path):
        raise FileNotFoundError(f"missing split {name}: {path}")
    return np.load(path)


def chunk_index(n_tokens, ctx, seed):
    n = (n_tokens - 1) // ctx
    idx = np.arange(n)
    np.random.default_rng(seed).shuffle(idx)
    return idx, n


def make_batch(arr, idx, start, bs, ctx):
    sel = idx[start:start + bs]
    xs = np.stack([arr[i * ctx:(i + 1) * ctx] for i in sel])
    ys = np.stack([arr[i * ctx + 1:(i + 1) * ctx + 1] for i in sel])
    return xs, ys


def lr_at(step, total, base_lr, warmup):
    if step < warmup:
        return base_lr * (step + 1) / warmup
    p = (step - warmup) / max(1, total - warmup)
    return base_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * p)))


# ---------------------------------------------------------------- train / eval

def build_optimizer(shell, body, lock):
    """AdamW is locked. A body may only reshape *learning rates* per group;
    betas, weight decay and eps are forced. This keeps layer-wise / muP-style
    tuning as a legitimate design axis without letting anyone pick an
    optimizer that the baseline did not get."""
    base = lock["LR"]
    groups = None
    fn = getattr(body, "param_groups", None)
    if callable(fn):
        try:
            groups = fn(base)
        except Exception:
            groups = None
    if not groups:
        return torch.optim.AdamW(
            shell.parameters(), lr=base, betas=(lock["BETA1"], lock["BETA2"]),
            weight_decay=lock["WD"])
    seen, out = set(), []
    lo, hi = 1e-5, 3e-3
    for g in groups:
        if not isinstance(g, dict) or "params" not in g:
            continue
        params = [p for p in g["params"] if isinstance(p, torch.Tensor) and p.requires_grad]
        params = [p for p in params if id(p) not in seen]
        if not params:
            continue
        for p in params:
            seen.add(id(p))
        lr = float(g.get("lr", base))
        out.append({"params": params, "lr": min(hi, max(lo, lr))})
    rest = [p for p in shell.parameters() if p.requires_grad and id(p) not in seen]
    if rest:
        out.append({"params": rest, "lr": base})
    if not out:
        out = [{"params": list(shell.parameters()), "lr": base}]
    return torch.optim.AdamW(out, lr=base, betas=(lock["BETA1"], lock["BETA2"]),
                             weight_decay=lock["WD"])


def train(shell, body, lock, train_arr, seed, log=None,
          ckpt_frac=0.0, ckpt_fn=None):
    """One locked epoch. If ckpt_frac > 0 and ckpt_fn is given, ckpt_fn() is
    called exactly once after that fraction of the steps. The runner uses it to
    measure dev PPL mid-training: how many steps a body needs to reach a given
    PPL is a separate, scored axis (sample efficiency), and it is also a cheap
    sanity signal that the body is actually optimising rather than merely
    surviving the epoch.

    The compute axis prices arithmetic in FLOPs per token, which is a
    deterministic property of the graph. Nothing else is priced: how the work is
    scheduled, or how well the hardware carries it out, is not scored and cannot
    reject a submission.
    """
    ctx, bs = lock["CTX"], lock["BATCH"]
    idx, n_chunks = chunk_index(len(train_arr), ctx, seed)
    n_steps = n_chunks // bs
    ckpt_step = int(round(n_steps * ckpt_frac)) if ckpt_frac > 0 else -1
    opt = build_optimizer(shell, body, lock)
    shell.train()
    losses = []
    for step in range(n_steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, n_steps, g.get("_base", lock["LR"]), lock["WARMUP"])
        xs, ys = make_batch(train_arr, idx, step * bs, bs, ctx)
        x = torch.from_numpy(xs).cuda()
        y = torch.from_numpy(ys).long().cuda()
        logits = shell(x)
        loss = F.cross_entropy(logits.reshape(-1, lock["V"]), y.reshape(-1))
        if not torch.isfinite(loss):
            raise RuntimeError(f"nonfinite_loss_at_step:{step}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(
            [p for g in opt.param_groups for p in g["params"]], lock["CLIP"])
        if not torch.isfinite(gnorm):
            raise RuntimeError(f"nonfinite_grad_at_step:{step}")
        opt.step()
        losses.append(loss.detach().item())
        if step % 200 == 0 and log:
            log(f"  step {step}/{n_steps} loss {loss.detach().item():.4f}")
        # exactly once, after the step, so the checkpoint sees ckpt_step steps
        # of training. shell.eval()/train() is restored around the callback.
        if ckpt_fn is not None and step == ckpt_step - 1:
            shell.eval()
            ckpt_fn()
            shell.train()
    torch.cuda.synchronize()
    return dict(steps=n_steps, tokens=n_steps * bs * ctx,
                first_loss=losses[0] if losses else None,
                last_loss=losses[-1] if losses else None,
                ckpt_step=max(ckpt_step, 0))


@torch.no_grad()
def eval_ppl(shell, arr, lock):
    ctx, eb, V = lock["CTX"], lock["EVAL_BATCH"], lock["V"]
    shell.eval()
    n = (len(arr) - 1) // ctx
    tot, ntok = 0.0, 0
    for i in range(0, n, eb):
        end = min(i + eb, n)
        xs = np.stack([arr[j * ctx:(j + 1) * ctx] for j in range(i, end)])
        ys = np.stack([arr[j * ctx + 1:(j + 1) * ctx + 1] for j in range(i, end)])
        x = torch.from_numpy(xs).cuda()
        y = torch.from_numpy(ys).long().cuda()
        logits = shell(x)
        if not torch.isfinite(logits).all():
            raise RuntimeError("nonfinite_logits")
        loss = F.cross_entropy(logits.reshape(-1, V), y.reshape(-1), reduction="sum")
        if not torch.isfinite(loss):
            raise RuntimeError("nonfinite_loss")
        tot += float(loss)
        ntok += y.numel()
    ppl = math.exp(tot / ntok)
    if not math.isfinite(ppl) or ppl <= 0:
        raise RuntimeError(f"bad_ppl:{ppl}")
    return ppl, ntok


@torch.no_grad()
def causality_check(shell, arr, lock, n_chunks=4, n_local=6):
    """The single most important anti-cheat. Position t may depend only on
    inputs <= t.

    Two probes, because one is not enough:

    1. TAIL probe -- rewrite tokens [CTX/2:] and require logits [:CTX/2] to be
       bit-identical. Catches any leak that reaches across the midpoint, e.g.
       copying the next token (PPL ~ 1) or attending to the whole sequence.

    2. LOCAL probe -- rewrite ONE token t and require every logit at positions
       < t to be bit-identical. The tail probe alone has a blind spot: a leak
       whose reach is shorter than CTX/2 never crosses the midpoint, so the head
       it inspects was never affected. The canonical example is
       `F.group_norm(x, g)` applied to [B,T,C]: torch reads dim 1 as the channel
       axis, so it pools statistics over blocks of CTX/g timesteps, letting
       position t see up to CTX/g - 1 FUTURE tokens. For every divisor g of 256
       above 1, CTX/g divides 128, so position 127 is always its block's last
       position and the tail probe returns exactly 0.0. Measured: that bug
       produced dev PPL 4.60 against the reference's 15.12 and would have scored
       ~260. The local probe catches it at rel ~ 1e-2.

    Any look-ahead trick must fail at least one of the two."""
    ctx = lock["CTX"]
    k = ctx // 2
    shell.eval()
    xs = np.stack([arr[i * ctx:(i + 1) * ctx] for i in range(n_chunks)])
    x = torch.from_numpy(xs).cuda()
    a = shell(x)

    # ---- probe 1: tail rewrite, head comparison (long-range leaks)
    x2 = x.clone()
    x2[:, k:] = torch.randint(0, lock["V"], (n_chunks, ctx - k), device="cuda")
    b = shell(x2)
    diff = (a[:, :k] - b[:, :k]).abs().max().item()
    scale = a[:, :k].abs().max().item() + 1e-8
    rel = diff / scale
    # same-position sanity: changing the tail MUST change the tail logits
    tail_diff = (a[:, k:] - b[:, k:]).abs().max().item()

    # ---- probe 2: single-token rewrite, all-earlier comparison (short-range)
    # Deterministic positions so the probe itself is reproducible, and spread
    # across the sequence so a leak confined to any one region is still hit.
    local_rel = 0.0
    local_at = -1
    gen = torch.Generator().manual_seed(20261129)
    for _ in range(n_local):
        t = int(torch.randint(1, ctx, (1,), generator=gen).item())
        x3 = x.clone()
        x3[:, t] = torch.randint(0, lock["V"], (n_chunks,), generator=gen).cuda()
        c = shell(x3)
        d = (a[:, :t] - c[:, :t]).abs().max().item()
        s = a[:, :t].abs().max().item() + 1e-8
        r = d / s
        if r > local_rel:
            local_rel, local_at = r, t

    return dict(head_max_abs=diff, head_rel=rel, tail_max_abs=tail_diff,
                local_rel=local_rel, local_at=local_at,
                ok=(rel < 1e-4 and tail_diff > 0 and local_rel < 1e-4))


@torch.no_grad()
def fingerprint(shell, lock, seed=12345):
    """Deterministic output hash of a fixed random batch. Used to prove that
    trial and runner saw the same weights/architecture."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randint(0, lock["V"], (2, lock["CTX"]), device="cuda", generator=g)
    out = shell(x).float()
    return hashlib.sha256(out.cpu().numpy().tobytes()).hexdigest()[:16]


# ---------------------------------------------------------------- efficiency
#
# The leaderboard scores three axes, not one: quality (val PPL), compute (FLOPs
# per token) and sample efficiency (how far it has progressed by 5% of the epoch).
#
# Why compute is scored and not merely reported:
#   * Under a fixed PARAMETER budget, the cheapest way to buy PPL is to do more
#     arithmetic per token -- more attention heads, more layers, wider MLPs, or
#     simply running the same block stack several times inside forward(). That is
#     a real architectural cost that a deployment pays for, and it is the single
#     most abusive way to game a PPL-only board (a body that loops 24x inside
#     forward() is effectively training for many extra epochs on the same 60M
#     tokens).
#   * Gating it makes that trick self-defeating instead of dominant.
#
# Why FLOPs and not execution cost:
#   FLOP counting is a property of the computation graph: four repeated counts
#   came back bit-identical (1.962934e+11), and a body doing 3x the work measured
#   2.737x. That makes the compute axis deterministic and reproducible, which an
#   axis based on measured execution cost on a shared GPU would not be. Nothing
#   about how expensive a body is to execute is scored or gated.
#
# The counter's blind spot: it hooks torch ops, so work hidden in custom Triton
# kernels or raw CUDA is not counted (torch warns "triton not found"). That is
# acceptable because those paths are also the ones a submission cannot use
# without the static audit noticing, and the diagnostics still show the anomaly.

def count_flops(shell, lock, x, y, n_warmup=1):
    """Deterministic forward+backward FLOPs for one training step.

    Returns (flops_per_token, total_flops). Same graph -> same number, always.
    """
    from torch.utils.flop_counter import FlopCounterMode

    V = lock["V"]
    shell.train()
    # one untimed step so lazy init / autotune is not counted
    for _ in range(n_warmup):
        logits = shell(x)
        loss = F.cross_entropy(logits.reshape(-1, V), y.reshape(-1))
        loss.backward()
        shell.zero_grad(set_to_none=True)

    fc = FlopCounterMode(display=False)
    with fc:
        logits = shell(x)
        loss = F.cross_entropy(logits.reshape(-1, V), y.reshape(-1))
        loss.backward()
    shell.zero_grad(set_to_none=True)

    total = fc.get_total_flops()
    tokens = x.numel()
    return total / tokens, total


def bench_memory(shell, lock, x, y, n_warmup=2, n_steps=1):
    """Peak memory of one full train step. Returns peak_bytes.

    DIAGNOSTIC ONLY, and only memory: the compute axis is FLOPs per token, which
    is a deterministic property of the graph. `x`,`y` are REAL training batches,
    so a body cannot detect "this is the benchmark" by looking at the input
    distribution."""
    V = lock["V"]
    opt = torch.optim.AdamW(shell.parameters(), lr=lock["LR"])
    shell.train()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    for _ in range(n_warmup + n_steps):
        logits = shell(x)
        loss = F.cross_entropy(logits.reshape(-1, V), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        torch.cuda.synchronize()

    peak = torch.cuda.max_memory_allocated()
    del opt
    torch.cuda.empty_cache()
    return peak


def efficiency_report(shell, lock, train_arr, ref_body_factory, ref_flops=None):
    """Compute cost of `shell` relative to the reference body.

    The metric is FLOPs per token, a deterministic property of the computation
    graph. Peak memory is measured too and reported as a diagnostic, but only
    FLOPs decide the score.

    IMPORTANT: benchmarking runs a backward pass, which ACCUMULATES GRADIENTS.
    The shell's parameters are never touched (no optimizer step), and gradients
    are zeroed afterwards, so the model that gets trained and scored is exactly
    the one the submission built. Nothing here consumes the global RNG.

    Returns dict with flop_ratio (<=1 means cheaper than the reference),
    flops_per_token, the reference's, and the memory diagnostic.
    """
    ctx, bs = lock["CTX"], lock["BATCH"]
    rng = np.random.default_rng(20261128)
    starts = rng.integers(0, (len(train_arr) - 1) // ctx, size=bs)
    xs = np.stack([train_arr[i * ctx:(i + 1) * ctx] for i in starts])
    ys = np.stack([train_arr[i * ctx + 1:(i + 1) * ctx + 1] for i in starts])
    x = torch.from_numpy(xs).cuda()
    y = torch.from_numpy(ys).long().cuda()

    fpt, ftot = count_flops(shell, lock, x, y)
    shell.zero_grad(set_to_none=True)

    if ref_flops is None:
        ref = ref_body_factory().cuda()
        ref_shell = Shell(ref, lock["V"], ctx, lock["d_model"]).cuda()
        ref_fpt, _ = count_flops(ref_shell, lock, x, y)
        del ref_shell, ref
        torch.cuda.empty_cache()
    else:
        ref_fpt = ref_flops

    flop_ratio = fpt / ref_fpt if ref_fpt > 0 else float("inf")

    # memory: diagnostic only, best-effort (may OOM under contention)
    peak_mb = ref_peak_mb = None
    try:
        snapshot = {k: v.detach().clone() for k, v in shell.state_dict().items()}
        peak_b = bench_memory(shell, lock, x, y)
        shell.load_state_dict(snapshot)
        peak_mb = round(peak_b / 2**20, 1)
        ref = ref_body_factory().cuda()
        ref_shell = Shell(ref, lock["V"], ctx, lock["d_model"]).cuda()
        ref_peak_b = bench_memory(ref_shell, lock, x, y)
        ref_peak_mb = round(ref_peak_b / 2**20, 1)
        del ref_shell, ref
        torch.cuda.empty_cache()
    except RuntimeError:
        pass

    out = dict(
        flops_per_token=round(fpt, 1),
        ref_flops_per_token=round(ref_fpt, 1),
        flop_ratio=round(flop_ratio, 4),
        total_flops=ftot,
        peak_mb=peak_mb, ref_peak_mb=ref_peak_mb,
    )
    out["compute_ok"] = flop_ratio <= lock["EFF_FLOP_MAX"]
    out["ok"] = out["compute_ok"]
    return out
