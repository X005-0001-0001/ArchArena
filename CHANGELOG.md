# Changelog

All notable changes to ArchArena are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/);
versioning follows [Semantic Versioning](https://semver.org/).

## [1.0.0] — 2026-11-28

First public release.

### The benchmark

- **Task**: replace only the `Body` of a frozen 2.77M-parameter GPT shell.
  Interface is `Body.forward(h: [B, 256, 128]) -> [B, 256, 128]`.
- **Scoring**: `0.70*quality + 0.15*compute + 0.15*sample`, reference 11-layer
  Transformer = 100.00.
- **Five rounds** per model, one fresh session each, seed `N-1` for round `N`;
  the reported score is the five-round mean. A rejected round is charged the
  worst value on every axis (PPL 4096, compute 0, sample 0).

### Dataset

- 60,000,000 training tokens (exactly one epoch, 7,324 steps) = **21.7
  tokens/parameter**, at the compute-optimal ~20 regime.
- 500,000 public `dev` tokens; 500,000 hidden `val`; 500,000 hidden `audit`.
- `dev`/`val`/`audit` are story-level-shuffled disjoint slices of the
  TinyStories *validation* split, so they stay unseen no matter how much of the
  *train* split is used.

### Fixed since the pre-release iteration

- **Cross-split contamination removed.** TinyStories' train and validation
  splits are not disjoint (~3.6% of validation stories also occur in train).
  At the earlier 10M-token budget this leaked 0.36% of val; at 60M it leaked
  **3.60%**, because 60M covers 13% of the corpus instead of 2%. The data
  pipeline now purges every validation-split story from train (885 stories
  skipped). Measured overlap after the fix: val 0.0000%, audit 0.0000%,
  dev 0.0008%.
- **Training budget raised 10M → 60M tokens.** At 3.6 tokens/param the model
  was severely undertrained and the final PPL was dominated by the random seed
  (single-round composite std 0.78). At 21.7 tokens/param the seed spread is
  0.27 per round and 0.12 on the five-round mean, so the board discriminates
  real architectural differences.
- **Sample-efficiency checkpoint now lands past warmup.** At 60M the 5%
  checkpoint is step 366, clear of the 100-step warmup. Previously it was step
  61, inside warmup, which measured initialisation speed rather than
  convergence speed.
- **No time limit anywhere.** The earlier design capped training at 240 s as an
  enforced rejection path. This was removed: wall-clock is not reproducible on
  a shared GPU, and any deadline in the prompt makes a model narrate a
  countdown and stop early. Compute is priced in FLOPs, which are a
  deterministic property of the computation graph.

### Anti-cheat

Four hard gates, each tested against a real attack on every release
(`arena/shadow.py`, 10 adversarial bodies):

1. Causality probe — bit-identical prefix logits under tail perturbation.
2. Static AST audit — import allow-list, banned names, no file/network access.
3. Runtime audit hook — no writes outside the sandbox, no reads of `holdout/`.
4. Paranoid parameter count — recursive walk for hidden tensors.

Also rejected: >2.0x reference FLOPs/token, non-deterministic forward passes,
parameter count outside the budget band.

### Known limitations

- The hidden set is on the same physical disk as the referee (sealed outside
  agent-reachable directories, not physically isolated).
- Custom Triton/CUDA kernels are a FLOP-counting blind spot.
- Five rounds averages seed noise but does not remove a model's systematic style.
- Perplexity is not capability; this measures architecture research under a
  fixed budget.

### Licence

Released under **MIT**. A benchmark is only useful if people run it, extend it,
and build boards on their own hardware; copyleft would create friction for
exactly the adoption this project needs.

