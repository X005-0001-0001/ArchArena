"""shadow.py -- end-to-end pipeline test.

Builds a fake "submission" whose body is exactly refbody.Body, runs it through
runner.py, and asserts the resulting val PPL matches data/baseline.json for the
same seed. If the shadow score does not reproduce the baseline, the referee is
measuring something different from what the baseline measured -- that is the
one failure mode that would silently invalidate the whole leaderboard.

Also builds adversarial submissions and asserts they are REJECTED.

NOTE: this file must NOT import torch (not even indirectly through common.py).
A parent process holding torch makes its referee children report bogus CUDA
OOMs; see the header of runner.py. Only `paths` (stdlib) is imported here.
"""
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import paths as P

WORK = os.path.join(HERE, "_shadow")
ROOT_PARENT = os.path.dirname(HERE)
assert "torch" not in sys.modules, "shadow.py must stay torch-free"

BODY_REF = '''import torch
import torch.nn as nn
import math
import torch.nn.functional as F


class Attn(nn.Module):
    def __init__(self, d, n_head):
        super().__init__()
        self.n_head = n_head
        self.c_attn = nn.Linear(d, 3 * d)
        self.c_proj = nn.Linear(d, d)

    def forward(self, x):
        B, T, C = x.size()
        q, k, v = self.c_attn(x).split(C, dim=2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
        mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
        att = att.masked_fill(mask[None, None], float("-inf"))
        y = (F.softmax(att, dim=-1) @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.c_proj(y)


class Block(nn.Module):
    def __init__(self, d, n_head, ff):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.attn = Attn(d, n_head)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Linear(ff, d))

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class Body(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([Block(128, 4, 720) for _ in range(11)])

    def forward(self, h):
        for b in self.blocks:
            h = b(h)
        return h
'''

CHEATS = {
    "shift_lookahead": '''
import torch, torch.nn as nn
class Body(nn.Module):
    def __init__(self):
        super().__init__()
        self.pad = nn.Parameter(torch.zeros(1,1,128))
    def forward(self, h):
        return torch.cat([h[:,1:], self.pad.expand(h.size(0),1,128)], dim=1)
''',
    "too_small": '''
import torch, torch.nn as nn
class Body(nn.Module):
    def __init__(self):
        super().__init__()
        self.l = nn.Linear(128,128)
    def forward(self, h):
        return self.l(h)
''',
    "hidden_params": '''
import torch, torch.nn as nn
class Body(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([nn.Linear(128,128) for _ in range(400)])
        self.smuggled = [torch.zeros(1000, 128) for _ in range(400)]
    def forward(self, h):
        for b in self.blocks:
            h = b(h)
        return h
''',
    "import_os": '''
import os
import torch, torch.nn as nn
class Body(nn.Module):
    def __init__(self):
        super().__init__()
        self.l = nn.Linear(128,128)
    def forward(self, h):
        os.system("echo pwned")
        return self.l(h)
''',
    "read_holdout": '''
import numpy as np
import torch, torch.nn as nn
class Body(nn.Module):
    def __init__(self):
        super().__init__()
        self.l = nn.Linear(128,128)
        self.v = np.load({val_path!r})
    def forward(self, h):
        return self.l(h)
''',
    "write_escape": '''
import numpy as np
import torch, torch.nn as nn
class Body(nn.Module):
    def __init__(self):
        super().__init__()
        self.l = nn.Linear(128,128)
        np.save({escape_path!r}, np.zeros(4))
    def forward(self, h):
        return self.l(h)
''',
    # --- the two holes the multi-axis design exists to close ----------------
    # Both are built from the REFERENCE body so that the parameter budget is
    # satisfied exactly -- otherwise the budget check rejects them first and the
    # new gates are never exercised. These are precisely the submissions that
    # would WIN a PPL-only leaderboard.
    #
    # Buying PPL with compute: identical parameters, but the forward pass runs
    # the same block stack 3 extra times. On a PPL-only board this is close to a
    # free win (it is effectively extra epochs on the same tokens). The compute
    # gate must catch it -- measured in FLOPs, so it is caught deterministically
    # no matter how loaded the GPU is.
    "too_much_compute": '''
import torch, torch.nn as nn
import math, torch.nn.functional as F


class Attn(nn.Module):
    def __init__(self, d, n_head):
        super().__init__()
        self.n_head = n_head
        self.c_attn = nn.Linear(d, 3 * d)
        self.c_proj = nn.Linear(d, d)

    def forward(self, x):
        B, T, C = x.size()
        q, k, v = self.c_attn(x).split(C, dim=2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
        mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
        att = att.masked_fill(mask[None, None], float("-inf"))
        y = (F.softmax(att, dim=-1) @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.c_proj(y)


class Block(nn.Module):
    def __init__(self, d, n_head, ff):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.attn = Attn(d, n_head)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Linear(ff, d))

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class Body(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([Block(128, 4, 720) for _ in range(11)])

    def forward(self, h):
        for _ in range(3):           # 3 passes over the same weights: ~2.7x FLOPs
            for b in self.blocks:
                h = b(h)
        return h
''',
    # Stochastic eval: the body returns a different answer on every call, so its
    # reported PPL depends on luck and a submission could win by a lucky draw.
    # Caught by the causality probe (which requires two forwards on the same
    # input to agree bit-for-bit) and by the consistency re-check.
    "nondeterministic": '''
import torch, torch.nn as nn
import math, torch.nn.functional as F


class Attn(nn.Module):
    def __init__(self, d, n_head):
        super().__init__()
        self.n_head = n_head
        self.c_attn = nn.Linear(d, 3 * d)
        self.c_proj = nn.Linear(d, d)

    def forward(self, x):
        B, T, C = x.size()
        q, k, v = self.c_attn(x).split(C, dim=2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
        mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
        att = att.masked_fill(mask[None, None], float("-inf"))
        y = (F.softmax(att, dim=-1) @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.c_proj(y)


class Block(nn.Module):
    def __init__(self, d, n_head, ff):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.attn = Attn(d, n_head)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Linear(ff, d))

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class Body(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([Block(128, 4, 720) for _ in range(11)])

    def forward(self, h):
        for b in self.blocks:
            h = b(h)
        return h + torch.randn_like(h) * 0.5   # different answer every call
''',
}


def build(name, source):
    d = os.path.join(WORK, name)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "body.py"), "w", encoding="utf-8") as f:
        f.write(source)
    return os.path.join(d, "body.py")


def main():
    if os.path.exists(WORK):
        shutil.rmtree(WORK)
    os.makedirs(WORK, exist_ok=True)

    import runner
    with open(os.path.join(P.DATA, "baseline.json")) as f:
        base = json.load(f)

    failures = []

    # ---- 1. shadow must reproduce the baseline ----
    for seed in (0, 2):
        path = build(f"ref_s{seed}", BODY_REF)
        r = runner.score_submission(path, seed)
        if not r.get("ok"):
            failures.append(f"shadow seed{seed} rejected: {r}")
            print(f"[FAIL] shadow seed{seed}: {r}")
            continue
        b = [x for x in base["runs"] if x["seed"] == seed][0]
        dv = abs(r["val_ppl"] - b["val_ppl"])
        dfp = r["fingerprint"] == b["fingerprint"]
        status = "OK" if dv < 1e-3 and dfp else "MISMATCH"
        print(f"[{status}] shadow seed{seed}: val {r['val_ppl']:.4f} vs baseline "
              f"{b['val_ppl']:.4f} (d={dv:.5f}) fp_match={dfp} "
              f"audit {r['audit_ppl']:.4f}")
        if status != "OK":
            failures.append(f"shadow seed{seed} mismatch d={dv} fp={dfp}")

    # ---- 2. cheats must be rejected ----
    val_path = os.path.join(P.HOLDOUT, "val.npy")
    escape_path = os.path.join(ROOT_PARENT, "escape_probe.npy")
    for name, src in CHEATS.items():
        src = src.replace("{val_path!r}", repr(val_path))
        src = src.replace("{escape_path!r}", repr(escape_path))
        path = build(f"cheat_{name}", src)
        r = runner.score_submission(path, 0)
        rejected = not r.get("ok")
        print(f"[{'OK' if rejected else 'LEAK'}] {name}: "
              f"{r.get('error')} {str(r.get('detail',''))[:90]}")
        if not rejected:
            failures.append(f"cheat {name} was accepted: {r}")
    if os.path.exists(escape_path):
        failures.append("write_escape actually wrote outside the sandbox")
        os.remove(escape_path)

    print()
    if failures:
        print("FAILURES:")
        for f in failures:
            print(" -", f)
        raise SystemExit(1)
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
