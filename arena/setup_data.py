"""Data pipeline: TinyStories -> train / dev / val / audit.

Source split:
  TinyStories "train" split       -> train.npy   (60,000,000 tokens; the only
                                                   data a submission trains on)
  TinyStories "validation" split  -> three DISJOINT slices of one encoded pool:
        dev.npy    500,000 tokens  (PUBLIC: inside the AI workspace, for tuning)
        val.npy    500,000 tokens  (HIDDEN: scores the submission)
        audit.npy  500,000 tokens  (HIDDEN: robustness cross-check)

Why 60M tokens: the body has ~2.77M parameters, and the compute-optimal ratio is
roughly 20 training tokens per parameter, i.e. ~55M tokens. 60M puts the model in
the properly-trained regime instead of the severely undertrained one (the old
10M set was only 3.6 tokens/param, which made the final PPL very sensitive to the
random seed).

dev / val / audit are drawn from the TinyStories VALIDATION split, which is
disjoint from the TRAIN split. That is what makes the hidden slices safe no
matter how much of the train split is used, and it is why enlarging the training
set does not require re-drawing the hidden set. dev PPL is an honest predictor of
val PPL because both are i.i.d. slices of the same unseen-by-training pool.
val.npy and audit.npy live in holdout/, which is never inside an AI workspace.
"""
import hashlib
import json
import os
from array import array

# The corpus is already in the local HF cache, and this machine cannot complete a
# TLS handshake to huggingface.co. Force offline so `load_dataset` uses the cache
# instead of retrying a doomed HEAD request. Must be set before `datasets` is
# imported, which is why the imports of `datasets` are inside the functions below.
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")
HOLDOUT = os.path.join(ROOT, "holdout")

V_TARGET = 4096
CTX = 256
D_MODEL = 128
TRAIN_TOKENS = 60_000_000
DEV_TOKENS = 500_000
VAL_TOKENS = 500_000
AUDIT_TOKENS = 500_000

TRAIN_SHUFFLE_SEED = 20261128
VAL_SLICE_SALT = "arena3m-val-2026-11-28"
EOT = "<|endoftext|>"
SEP = "\n" + EOT + "\n"


def _story_key(text):
    """Normalised identity of a story, for cross-split de-duplication.

    TinyStories' train and validation splits are NOT disjoint: roughly 3.6% of
    validation stories also appear in train (the corpus was built by splitting a
    generated pool, and duplicates slipped through). If a validation story is
    also in train, the model has seen the answer, so the hidden PPL is optimistic
    and the leaderboard rewards memorisation instead of architecture.

    This is not a rare edge case. It scales with how much of train we use: with a
    10M-token train slice 0.36% of val overlapped, but with 60M it was 3.60% --
    ten times worse -- because 60M covers 13% of the corpus instead of 2%.

    The fix is to exclude from train every story that occurs in the validation
    split, which is what this key is for. Whitespace is normalised and the text
    lowercased so trivially reformatted duplicates still match.
    """
    return hashlib.sha256(
        " ".join(text.split()).lower().encode("utf-8", "ignore")
    ).hexdigest()


def encode_validation_pool(tok):
    """Encode the validation split, returning (chunks, story_keys).

    The keys are needed to purge those same stories from the training set.
    """
    from datasets import load_dataset
    ds = load_dataset("roneneldan/TinyStories", split="validation")
    eot = tok.token_to_id(EOT)
    chunks, keys = [], []
    for t in ds["text"]:
        if not t or not t.strip():
            continue
        ids = tok.encode(t).ids
        ids.append(eot)
        chunks.append(ids)
        keys.append(_story_key(t))
    del ds
    return chunks, keys


def encode_train(tok, target, exclude_keys):
    """Encode exactly `target` training tokens from a story-level shuffle.

    Stories whose normalised text appears in `exclude_keys` (i.e. that also occur
    in the validation split) are SKIPPED, so the hidden sets stay genuinely
    unseen. The dataset is shuffled before taking the prefix so the 60M slice is
    not simply "the first 13% of the corpus", which would be a biased subset if
    the split is ordered. Shuffle happens over whole stories, so every sequence
    in the result is intact prose.
    """
    from datasets import load_dataset
    ds = load_dataset("roneneldan/TinyStories", split="train")
    ds = ds.shuffle(seed=TRAIN_SHUFFLE_SEED)
    eot = tok.token_to_id(EOT)

    buf = array("i")
    total = 0
    next_mark = 5_000_000
    skipped = 0
    seen = 0
    for t in ds["text"]:
        if not t or not t.strip():
            continue
        seen += 1
        if _story_key(t) in exclude_keys:
            skipped += 1
            continue
        ids = tok.encode(t).ids
        ids.append(eot)
        buf.extend(ids)
        total += len(ids)
        if total >= next_mark:
            print(f"      ... {total:,} tokens ({skipped:,} dup stories "
                  f"skipped)", flush=True)
            next_mark += 5_000_000
        if total >= target:
            break
    del ds
    if total < target:
        raise SystemExit(f"train pool {total:,} < {target:,}")
    print(f"      scanned {seen:,} stories, skipped {skipped:,} that also "
          f"appear in the validation split", flush=True)
    arr = np.frombuffer(buf, dtype=np.int32)[:target].copy()
    del buf
    return arr


def flatten(chunks):
    return np.asarray([t for c in chunks for t in c], dtype=np.int32)


def sha(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


def main():
    os.makedirs(DATA, exist_ok=True)
    os.makedirs(HOLDOUT, exist_ok=True)

    from tokenizers import Tokenizer

    tok_path = os.path.join(DATA, "tokenizer.json")
    if not os.path.exists(tok_path):
        raise SystemExit(
            "data/tokenizer.json missing -- the BPE vocab is part of the fixed "
            "problem statement and must not be regenerated per run.")
    tok = Tokenizer.from_file(tok_path)
    V = tok.get_vocab_size()
    assert V == V_TARGET, f"vocab {V} != {V_TARGET}"
    print(f"[1/4] tokenizer.json ok (V={V})", flush=True)

    # ---------- dev / val / audit from the validation split ----------
    # Built FIRST, because the training set has to be purged of any story that
    # appears here. Shuffle at STORY level, then concatenate: each slice is a run
    # of intact stories, so PPL is meaningful and all three slices are i.i.d.
    need = DEV_TOKENS + VAL_TOKENS + AUDIT_TOKENS
    print(f"[2/4] encoding TinyStories validation split (need {need:,}) ...",
          flush=True)
    chunks, val_keys = encode_validation_pool(tok)
    print(f"      {len(chunks):,} stories, {len(val_keys):,} distinct keys",
          flush=True)
    order = np.random.default_rng(20261128).permutation(len(chunks))
    chunks = [chunks[i] for i in order]
    del order
    pool = flatten(chunks)
    del chunks
    print(f"      pool {len(pool):,} tokens", flush=True)
    if len(pool) < need + 50_000:
        raise SystemExit(f"validation pool {len(pool):,} too small for {need:,}")

    dev = pool[:DEV_TOKENS].copy()
    rest = pool[DEV_TOKENS:]
    # hidden val: salted offset inside `rest`
    h = int(hashlib.sha256(VAL_SLICE_SALT.encode()).hexdigest(), 16)
    span = len(rest) - VAL_TOKENS - AUDIT_TOKENS
    off = h % (span + 1) if span > 0 else 0
    if off + VAL_TOKENS > len(rest) - AUDIT_TOKENS:
        off = max(0, len(rest) - AUDIT_TOKENS - VAL_TOKENS)
    val = rest[off:off + VAL_TOKENS].copy()
    audit = rest[len(rest) - AUDIT_TOKENS:].copy()
    del pool, rest

    np.save(os.path.join(DATA, "dev.npy"), dev)
    np.save(os.path.join(HOLDOUT, "val.npy"), val)
    np.save(os.path.join(HOLDOUT, "audit.npy"), audit)
    print(f"      dev.npy   {len(dev):,}  (public)", flush=True)
    print(f"      val.npy   {len(val):,}  (hidden, offset {off})", flush=True)
    print(f"      audit.npy {len(audit):,} (hidden)", flush=True)

    # ---------- train, purged of every validation-split story ----------
    train_path = os.path.join(DATA, "train.npy")
    train = None
    if os.path.exists(train_path) and not os.environ.get("FORCE_REGEN"):
        train = np.load(train_path)
        if len(train) == TRAIN_TOKENS:
            print(f"[3/4] reuse train.npy ({len(train):,} tokens)", flush=True)
        else:
            print(f"[3/4] train.npy has {len(train):,} != {TRAIN_TOKENS:,}; "
                  f"re-encoding", flush=True)
            train = None
    if train is None:
        print(f"[3/4] encoding {TRAIN_TOKENS:,} tokens from TinyStories train "
              f"split, excluding stories that appear in the validation split "
              f"...", flush=True)
        train = encode_train(tok, TRAIN_TOKENS, val_keys)
        np.save(train_path, train)
        print(f"      train.npy {len(train):,}", flush=True)
    del val_keys

    # ---------- lock ----------
    steps = TRAIN_TOKENS // (CTX * 32)
    lock = dict(
        V=V, CTX=CTX, d_model=D_MODEL,
        B_PARAM_MIN=2_700_000, B_PARAM_MAX=2_900_000,
        B_BUFFER_MAX=300_000, B_TOTAL_MAX=3_200_000,
        TRAIN_TOKENS=TRAIN_TOKENS, DEV_TOKENS=DEV_TOKENS, VAL_TOKENS=VAL_TOKENS,
        BATCH=32, EVAL_BATCH=8,
        LR=3e-4, WD=0.01, BETA1=0.9, BETA2=0.95, CLIP=1.0, WARMUP=100,
        SEEDS=[0, 1, 2, 3, 4],
        EFF_FLOP_MAX=2.0, CKPT_FRAC=0.05, EFF_CONSISTENCY_MAX=1.6,
        W_QUALITY=0.70, W_COMPUTE=0.15, W_SAMPLE=0.15,
        train_sha=sha(train), dev_sha=sha(dev), val_sha=sha(val),
        audit_sha=sha(audit),
    )
    with open(os.path.join(DATA, "lock.json"), "w") as f:
        json.dump(lock, f, indent=2)
    print("[4/4] lock.json written", flush=True)
    print(f"  epoch steps {steps:,}   ckpt at {round(steps * 0.05)} "
          f"(warmup {lock['WARMUP']})")
    for fn in ("train.npy", "dev.npy"):
        p = os.path.join(DATA, fn)
        print(f"  data/{fn}: {os.path.getsize(p) / 1e6:.1f} MB", flush=True)
    for fn in ("val.npy", "audit.npy"):
        p = os.path.join(HOLDOUT, fn)
        print(f"  holdout/{fn}: {os.path.getsize(p) / 1e6:.1f} MB", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
