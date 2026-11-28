"""formula.py -- the scoring formulas, and nothing else.

Torch-free and dependency-free on purpose: three different consumers need the
exact same numbers, and they must never disagree.

  * score.py       the referee's aggregation (runs in the parent, no torch)
  * leaderboard.py renders the tables (parent, no torch)
  * trial.py       the AI's own workbench, so it can see its estimated score
                   while iterating instead of guessing

Keeping the formulas in one file means the number an AI sees in its workspace
during development is computed by the same code that produces the final board.
"""
import math

# a rejected round is charged the worst value on every axis
FAIL_PPL = 4096.0     # == V; the perplexity of a uniform distribution
FAIL_COMPUTE = 0.0
FAIL_SAMPLE = 0.0

COMPUTE_CAP = 150.0   # a merely cheap body must not buy the board with compute alone
SAMPLE_CAP = 150.0

# Fraction of the epoch at which the sample-efficiency checkpoint is taken.
# 5% is measured, not guessed. At the locked 60M-token budget the epoch is 7,324
# steps, so this checkpoint is step 366 -- past the 100-step warmup, which matters:
# a checkpoint inside warmup would measure initialisation speed rather than
# convergence. There the reference's dev PPL is 70.98 against 15.07 at the end of
# the epoch, a 4.7x range, and a body that reaches the same PPL in 10% fewer steps
# gains ~10 sample points (1.5 composite points) -- well above the 0.27-point
# single-round noise floor. At 25% the reference is already near its final PPL and
# the axis saturates, so every sane body scores ~100. See _ops/probe_curve.py.
CKPT_FRAC = 0.05

# Reference dev PPL at CKPT_FRAC, filled from baseline.json by set_reference().
# 70.9783 is the measured 5-seed mean for the reference 11-layer Transformer at
# the locked 60M-token budget. The literal here is only a fallback for the case
# where formula.py is imported without a baseline on disk.
REF_CKPT_PPL = 70.9783

# Fraction of the PPL gap the reference has closed at CKPT_FRAC. Kept for the
# progress-style diagnostic in the audit report.
REF_PROGRESS_AT_FRAC = 0.05


def set_reference(baseline):
    """Adopt the measured reference checkpoint PPL from baseline.json."""
    global REF_CKPT_PPL, REF_PROGRESS_AT_FRAC
    if not baseline:
        return REF_CKPT_PPL
    p = baseline.get("ref_ckpt_ppl")
    if p and p > 0:
        REF_CKPT_PPL = float(p)
    prog = baseline.get("ref_progress_at_frac")
    if prog and 0 < prog <= 1:
        REF_PROGRESS_AT_FRAC = float(prog)
    return REF_CKPT_PPL


def quality_score(val_ppl, baseline_ppl):
    """100 = the reference Transformer. Higher is better."""
    if val_ppl is None or not math.isfinite(val_ppl) or val_ppl <= 0:
        return 0.0
    return 100.0 * baseline_ppl / val_ppl


def compute_score(flop_ratio):
    """100 = the reference's FLOPs per token. Doing half the arithmetic -> 200.

    FLOPs are a property of the graph and repeat bit-identically, so this axis is
    deterministic: the same body always earns the same compute score. Capped at
    150 so that a body doing almost no arithmetic cannot buy the board with this
    axis alone -- it still has to reach a good PPL.
    """
    if not flop_ratio or not math.isfinite(flop_ratio) or flop_ratio <= 0:
        return FAIL_COMPUTE
    return min(COMPUTE_CAP, 100.0 / flop_ratio)


def sample_score(ckpt_ppl, ref_ckpt_ppl=None):
    """How far the body has progressed by CKPT_FRAC of the epoch.

    100 means "reached the reference's PPL at that point in training". Scored as
    a RATIO of PPL, because that is the metric with range left at the checkpoint:

        score = 100 * reference_ckpt_ppl / body_ckpt_ppl

    A body at half the reference's PPL scores 200 (capped at 150); a body that has
    barely started scores near 0. Ratio-of-PPL is scale-free and stays meaningful
    across bodies that end at different final PPLs.

    Why not "fraction of the final PPL gap closed": measured on the reference, at
    25% of the epoch it has already closed 99.2% of the linear gap, so that
    formulation saturates and cannot separate a body that gets most of the way
    early from one that gets there late.
    """
    if (not ckpt_ppl or not math.isfinite(ckpt_ppl) or ckpt_ppl <= 0):
        return FAIL_SAMPLE
    ref = ref_ckpt_ppl if (ref_ckpt_ppl and math.isfinite(ref_ckpt_ppl)
                           and ref_ckpt_ppl > 0) else REF_CKPT_PPL
    if ref <= 0:
        return FAIL_SAMPLE
    return max(0.0, min(SAMPLE_CAP, 100.0 * ref / ckpt_ppl))


def composite(quality, compute, sample, lock):
    wq = lock.get("W_QUALITY", 0.7)
    wc = lock.get("W_COMPUTE", 0.15)
    wp = lock.get("W_SAMPLE", 0.15)
    return wq * quality + wc * compute + wp * sample
