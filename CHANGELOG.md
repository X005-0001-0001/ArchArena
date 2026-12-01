# Changelog

All notable changes to ArchArena are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/);
versioning follows [Semantic Versioning](https://semver.org/).

## [1.2.1] — 2026-12-01

A round can be compromised without being worthless.

If a session is interrupted and then resumed with "go on", the resulting round is
no longer a clean single attempt, and averaging it into the mean silently assumes
that it is. Re-running the round is the correct fix, but at this size it can be
prohibitively expensive — so the referee now lets a round be excluded on the
record instead of deleted.

### Added

- `--rounds` accepts an explicit list as well as a count:
  `--rounds 5` (default, rounds 1..5), `--rounds 1,2,4,5,6` (drop round 3),
  `--rounds 1-3,5` (ranges allowed). Both `leaderboard.py new` and `score`
  accept the list form.

### Fixed

- `aggregate` labelled each row with its enumerate index, so scoring a subset
  renumbered it `1..N` and reported the wrong round numbers — round 4's data
  could be reported as round 3. Rows now carry the real round number.
- The rendered table and `list` output printed `/{ROUNDS}` from the global
  constant, so an entry scored over four rounds claimed `4/5`. They now show the
  actual number of scored rounds.

## [1.2.0] — 2026-11-30

The causality gate had a blind spot, and a real submission fell into it.

`F.group_norm(o, n_head)` on a `[B, T, C]` tensor is a genuine leak: torch reads
dim 1 as the channel axis, so GroupNorm pools statistics over blocks of
`CTX/n_head` *timesteps* and position `t` sees up to 15 future tokens. A
RetNet-style body written this way measured dev PPL **4.60** against the
reference's 15.12 — a composite near 260, on a body that is not causal.

The old probe rewrote tokens `[CTX/2:]` and compared logits `[:CTX/2]`. It
returned `head_rel = 0.000e+00` and **accepted the body**. The blindness is
structural: every divisor `g > 1` of 256 is even, so `CTX/g` always divides
`CTX/2 = 128`, and position 127 is always the last position of its block. Checked
across all 7 legal group counts — blind for 6 of 7.

### Fixed

- `common.causality_check` now runs a second probe: rewrite **one** token and
  require **every earlier** logit to be bit-identical. Catches the leak at
  `local_rel ≈ 2.4e-02` (threshold `1e-4`). The reference Transformer, two
  reference shadows, a corrected RetNet and the submission's own post-fix body
  all measure exactly `0.0`, so the new probe adds no false positives.
- `arena/shadow.py` carries the leak as a permanent adversarial case
  (`short_range_leak`), so the gate cannot regress to tail-only unnoticed.

### Documented

- `docs/design-notes.md` §7a records the blind spot, why it was structural, and
  the second trap: transposing to `[B, C, T]` is **still wrong** — GroupNorm
  pools over trailing dims, so the only causal form is per-timestep
  normalisation, e.g. `F.group_norm(o.reshape(B*T, C, 1), g)`.

## [1.1.0] — 2026-11-29

Round isolation. The five-round design was documented as "five fresh sessions,
independent by design", but nothing enforced it. In a real run, one model
inherited the previous round's finished body and continued from it: round 2
started at the architecture round 1 had spent three hours finding, then reported
a score built on it. The five-round mean was silently not a mean of five
independent attempts.

The cause was layout plus a helper that reused directories. Rounds of one model
live in sibling directories (`runs/<ai>/round1` … `round5`), so `../round1/` is
one relative path away, and `run.py new` reused an existing workspace without
asking whether it was still clean. Nothing checked for either.

### Added

- `run.py seal --ai --round`: move a finished round's non-canonical files
  (candidate bodies, experiment logs, `NOTES.md`, `__pycache__`) out of the runs
  tree into `runs_sealed/<ai>/round<N>/`. The evidence is kept; the path is
  broken. `submit` now seals automatically (`--keep` opts out).
- `residue()` in `run.py`: the canonical workspace tree is now an explicit
  constant, and anything outside it is reported.
- `leaderboard.py score` warns when two rounds submit byte-identical bodies, so
  a copied round can no longer pass as an independent sample.
- A prompt rule telling the model not to read neighbouring directories, and to
  ignore material that appears to come from another round.

### Changed

- `run.py new` now refuses a workspace that still contains residue from an
  earlier run, instead of printing "Reusing it" and continuing. The message
  names the offending paths and the `seal` command that fixes them.
- `trial.py --seed` default changed from `0` to `12345`. `0` is the first seed
  the referee uses to score a round, so iterating on it tuned the design against
  the exact initialisation it would be graded on. `12345` is outside
  `lock.json`'s `SEEDS`, so a dev number obtained with it is an honest estimate
  rather than a fitted one.

### Fixed

- A workspace left over from an interrupted round could be silently reused with
  a `body.py` that was not the starter body.

## [1.0.1] — 2026-11-29

The prompt was missing. The repository shipped the referee but not the task
statement, so a third party could score a body but had no way to run the
benchmark: nothing said what to send a model. This release adds it, and fixes
what writing it down exposed.

### Added

- **`PROMPT.md`** — the exact text pasted to a model, one paste per round.
  Placeholders `{{AI_NAME}}`, `{{ROUND}}`, `{{WORKSPACE}}`. The payload is
  ASCII-only and contains no time or pacing vocabulary.
- **`docs/prompt.md`** — the same text annotated: why the prompt states the
  architectural-diversity preference, why it says "you are on your own" in the
  first paragraph, why the four rejections are stated up front, and why it tells
  the model to keep a valid body at all times.
- **`arena/run.py new` now renders the prompt** into `_PASTE_ME.txt`, filling all
  three placeholders, alongside the workspace `README.md`, starter `body.py` and
  `arena/refbody.py`.
- README (both languages) documents the operator loop: `new` → paste → `submit` →
  `score` → `render`.

### Fixed

- **`run.py --help` crashed** with `TypeError: %o format: an integer is
  required, not dict`. The subcommand help string `"10% of the epoch"` was being
  read as an argparse format specification. Escaped to `10%%`.
- **Prompt extraction was silently truncating.** `run.py` split on
  `"===BEGIN==="`; the prose above the payload mentions the marker, so the split
  matched the header and the bundle began mid-sentence. Now line-anchored with an
  assertion that exactly one marker of each kind exists.
- **`run.py new` gave a traceback when `setup_data.py` had not been run.** It now
  names the missing files and the command that produces them. An interrupted run
  that left a partial workspace is detected instead of silently reused.
- **`{{WORKSPACE}}` was never substituted**, so every pasted prompt would have
  told the model to `cd` to the literal string `{{WORKSPACE}}`.

### Corrected

- **The dev-vs-val caveat had its sign backwards** in the prompt handed to models.
  It said the reference's dev PPL is *better* than its hidden-val PPL and that
  final quality would land a point or two *below* dev. The measured baseline is
  the opposite: dev PPL 15.0213 vs val 14.9572, i.e. dev is **0.43% worse**, so
  dev is a slight *underestimate* of hidden quality. Two errors in one sentence —
  wrong direction and a "point or two" magnitude when the real gap is 0.4%.

  Impact: none on any score. The sentence is advice, not a formula; scoring reads
  `baseline.json`, never the prompt. It is corrected because a published
  benchmark cannot tell its participants something false about its own baseline.

---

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

