"""paths.py -- torch-free constants and config readers.

The referee's PARENT process must never import torch. On this platform a
parent process that has imported torch makes its child processes report
bogus CUDA OOMs ("Tried to allocate 32 MiB ... 10.95 GiB free"), which would
fail every honest submission. So anything the parent needs (paths, lock.json,
baseline.json) lives here, with no torch import anywhere in the chain.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")
HOLDOUT = os.path.join(ROOT, "holdout")

SPLIT_DIR = {"train": DATA, "dev": DATA, "val": HOLDOUT, "audit": HOLDOUT}


def load_lock():
    with open(os.path.join(DATA, "lock.json")) as f:
        return json.load(f)


def load_baseline():
    path = os.path.join(DATA, "baseline.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def split_path(name):
    if name not in SPLIT_DIR:
        raise KeyError(f"unknown split {name!r}; expected {list(SPLIT_DIR)}")
    return os.path.join(SPLIT_DIR[name], f"{name}.npy")
