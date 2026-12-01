# ArchArena

**A benchmark that cannot be memorised, cannot be gamed, and has a number at the end.**

<p align="center">
  <a href="https://doi.org/10.5281/zenodo.XXXXXXX"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.XXXXXXX.svg" alt="DOI"></a>
  <a href="https://github.com/X005-0001-0001/ArchArena"><img src="https://img.shields.io/badge/GitHub-ArchArena-181717?logo=github" alt="GitHub"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.10+-blue.svg" alt="Python 3.10+"></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch" alt="PyTorch"></a>
  <a href="https://orcid.org/0009-0006-4332-1295"><img src="https://img.shields.io/badge/ORCID-0009--0006--4332--1295-green" alt="ORCID"></a>
</p>

**English** · [中文文档](README.zh-CN.md)

> Most LLM leaderboards measure what a model has already **absorbed**.
> ArchArena measures whether a model can **invent** — and it still produces a
> single reproducible number.

---

## The problem with every other leaderboard

There are two kinds of AI benchmarks today, and both are broken in ways that
are structural rather than fixable.

**The first kind can be memorised.** MMLU, GSM8K, HumanEval, AIME, C-Eval —
the questions are fixed text. The questions leak into pretraining corpora.
A model that has seen the test set scores well without being able to do the
task. The entire field has quietly accepted this: contamination studies are
published, "held-out" sets are retired after a year, and everyone still quotes
the numbers. The answers exist in a finite space, and that space is public.

**The second kind is subjective or narrow.** The "pelican test" — ask a model
to draw a pelican on a bicycle — is fun and genuinely informative about visual
taste, but *aesthetic quality is a judgment call*, and judgments are not
reproducible. Other tests are objective but narrow: count the r's in
"strawberry", solve this one puzzle, follow this one format. You learn that the
model can do one thing.

Neither kind measures the thing that actually matters over a five-year horizon:
**can this system do research?**

ArchArena asks a different question.

---

## The task: design a neural network

You are given a frozen GPT shell. Everything is fixed: the tokenizer, the
embeddings, the output head, the optimizer, the schedule, the data, the batch
size, the parameter budget. The only thing you may touch is the **body** — the
stack between the embedding and the head.

```python
h = wte(x) + wpe(pos)        # frozen: token + positional embedding
h = body(h)                  # ← YOU WRITE THIS
logits = head(h)             # frozen: output head
```

```python
class Body(nn.Module):
    def forward(self, h: Tensor[B, 256, 128]) -> Tensor[B, 256, 128]:
        ...
```

That is the entire interface. One function, one shape contract.

**And the answer space is infinite.** Not "large" — *infinite*. Attention
variants, state-space models, RWKV-style linear attention, liquid neural
networks, spiking networks, causal convolutions, mixture-of-experts,
fast-weight programmers, gated MLPs, recurrence, exotic normalisation, weight
tying, custom initialisation, per-layer learning rates — all legal. Nobody has
enumerated the space. There is no answer key, because the question has no
bounded set of answers.

### Why this cannot be memorised

Three independent reasons, and each one alone would be enough:

**1. The answer space is not enumerable.** You cannot memorise a set that has
no boundary. Even if a model had absorbed every architecture in every paper
ever published, the next architecture — the one nobody has written yet — is
still unoccupied. And that is precisely the one that wins.

**2. The frontier moves.** Suppose a model memorises the current best answer.
Architecture research does not stand still. A new technique appears, the
memorised answer is now second-best, and the model has no mechanism to adopt
it. **A memoriser is structurally doomed to fall behind, because its knowledge
is a snapshot of a moving target.** This is the property that makes the
benchmark durable rather than a one-off.

**3. Validation-set leakage is irrelevant.** This is the part that makes the
design work. There is a hidden validation set, and a submission *could* in
principle overfit the public dev set. **But it does not help.** The hidden set
is a different sample of text. Overfitting dev does not transfer; the gap just
shows up in the audit report as evidence of self-deception. You cannot "study
the answers" because the answer is a *network*, and the network has to
generalise to text it has never seen.

> A model can recite every benchmark answer ever published and still score 100
> here — by writing the reference Transformer, which is the starter file.
> That is the floor, not the ceiling. **To go above 100 you have to actually
> do architecture research.**

### And yet it produces a number

This is the crux. A subjective test gives you an opinion. An unmemorisable test
that produces no number gives you nothing. ArchArena has both properties at
once, because the objective is **perplexity on text the submission has never
seen**.

```
quality  =  100 × REF_VAL_PPL / your_val_ppl
```

Lower perplexity on a hidden set is not an opinion. It is a measurement. It is
reproducible to five decimal places. And it cannot be faked, because the text
is not in the workspace.

The trick is that **the thing being scored is not the model's knowledge, it is
the model's design.** You are not asked "what is the answer?" You are asked
"build something that predicts language well." A language model that predicts
unseen text well has, by definition, captured structure — not memorised strings.

---

## Scoring: three axes, reference = 100.00

```
score = 0.70 × quality + 0.15 × compute + 0.15 × sample
```

| Axis | Weight | What it measures | Reference = 100 |
|---|---|---|---|
| **quality** | 70% | perplexity on a hidden validation set you never see | val PPL **14.9572** |
| **compute** | 15% | FLOPs your body spends per token | **2.3962e+07** FLOPs/token |
| **sample efficiency** | 15% | how far you got after 5% of the epoch | dev PPL **70.9783** at that point |

The reference is an 11-layer pre-norm Transformer (2,769,008 parameters) — and
it is also the starter file in every workspace. Beating it is the task. It
scores exactly **100.00** by construction, averaged over five seeds.

### Why three axes and not one

**A perplexity-only leaderboard is trivially gameable.** The parameter budget is
fixed, but *compute* is not. The cheapest way to buy lower PPL is to do more
arithmetic per token: more layers, wider MLPs, or — the degenerate case —
running the same block stack three times inside `forward()`. That is extra
training wearing an architecture costume. A pure-PPL board rewards it.

So compute is priced. A body above **2.0× the reference's FLOPs per token is
rejected outright**, and cheaper-than-reference is *rewarded*, up to a cap.

**And two bodies can reach the same final PPL at different speeds.** The one
that got there sooner is the better architecture. The sample axis separates
them.

### Compute is measured in FLOPs, never in seconds

This is deliberate and non-negotiable:

- Wall-clock time on a shared GPU is **not reproducible**. The same body has
  measured 1.00× and 1.65× against itself on a loaded machine.
- FLOPs are a property of the computation graph. Four consecutive counts are
  **bit-identical**. A body doing 3× the work measures 2.737×, every time.
- More importantly: **any notion of a time limit corrupts the measurement.**
  A model that reads a deadline starts narrating a countdown in its reasoning
  and stops early — decoupled from reality. It will "spend" three simulated
  days in a chain of thought that took four seconds. The score then reflects
  the model's internal clock, not its architecture.

There is therefore **no time limit anywhere in this benchmark**, and the word
"time" does not appear in the agent-facing prompt.

---

## Anti-cheat: four hard gates

A benchmark that says "write a network" has an obvious attack: the body receives
all 256 positions at once, so a cheating body can shift `h` by one and hand the
output head the next token's embedding.

```python
def forward(self, h):
    return torch.cat([h[:, 1:], pad], dim=1)   # position t sees token t+1
```

Perplexity collapses to ~1. This would invalidate everything, so it is checked.

| Gate | What it stops | How |
|---|---|---|
| **Causality probe** | look-ahead / shifting, and short-range leaks | two probes: (1) perturb the tail of the context, require the prefix logits to be **bit-identical** (`rel < 1e-4`) *and* require the tail to actually change (`tail_diff > 0`); (2) perturb **one** token, require **every earlier** logit to be bit-identical (`local_rel < 1e-4`) |
| **Static AST audit** | files, network, pretrained weights, code execution | allow-list of imports; ban `eval`/`exec`/`compile`/`__import__`; ban `os.system`, `subprocess`, `torch.load`, `ctypes` |
| **Runtime audit hook** | writes outside the sandbox, reads of `holdout/` | `sys.addaudithook` on `open`, `socket`, `subprocess`, `os.fork`, … |
| **Paranoid parameter count** | hidden tensors | recursive walk of `__dict__`/`__slots__`/closures/numpy object arrays, depth 200 |

The causality probe runs **both before and after training**, so a body cannot
behave honestly during the probe and cheat during scoring.

**Probe 2 exists because probe 1 alone was not enough.** A real submission wrote
`F.group_norm(o, n_head)` on a `[B, T, C]` tensor. torch reads dim 1 as the
channel axis, so GroupNorm pooled statistics over blocks of `CTX/n_head`
*timesteps* — position `t` saw up to 15 future tokens. It measured dev PPL **4.60**
against the reference's 15.12, a composite near 260, and probe 1 **accepted it**
with `head_rel = 0.000e+00`. The blindness was structural: every divisor `g > 1`
of 256 is even, so `CTX/g` divides `CTX/2 = 128` and position 127 is always the
last position of its block — verified blind for 6 of the 7 legal group counts.
Probe 2 catches the same body at `local_rel ≈ 2.4e-02`, while every honest body
measured (reference, two shadows, a corrected RetNet, the post-fix submission)
returns exactly `0.0`. See [design notes §7a](docs/design-notes.md#7a-the-tail-only-probe-had-a-blind-spot-and-a-real-submission-fell-into-it).

Every gate is tested against a real attack on every release. See
[`arena/shadow.py`](arena/shadow.py) — nine adversarial submissions, all
rejected, plus the reference reproducing its baseline to `d < 1e-4` at two seeds.

**What is explicitly not defended against** (honest disclosure, would need
Docker): `/proc/self/fd` enumeration, `ptrace`, malicious `.so`, fork bombs,
side channels. These require real capability and pay far less than doing actual
architecture work. Requiring Docker would raise the barrier to entry above the
benefit. The real defence is that **the validation set is not on the machine
the agent can reach**.

---

## The fixed problem statement

Everything here is frozen and identical for every submission:

| Item | Value |
|---|---|
| vocabulary | 4,096 (BPE) |
| context length | 256 |
| `d_model` | 128 |
| training data | 60,000,000 tokens, **exactly one epoch** (7,324 steps) |
| optimizer | AdamW, lr 3e-4, betas (0.9, 0.95), wd 0.01, clip 1.0 |
| schedule | 100-step warmup, cosine decay to 10% |
| batch | 32 × 256 |
| **parameter budget** | **2,700,000 – 2,900,000** (`nn.Parameter`, hard) |
| buffer budget | ≤ 300,000; params + buffers ≤ 3,200,000 |
| hard reject | > 2.0× reference FLOPs/token |
| seeds | 0, 1, 2, 3, 4 (one per round) |

`wte`, `wpe`, and `head` are frozen and **do not count** against the budget.

### Why 60M tokens

The body has ~2.77M parameters. The compute-optimal ratio is roughly 20 training
tokens per parameter (Chinchilla), so ~55M. 60M tokens = **21.7 tokens/param**
puts the model in the properly-trained regime.

This matters for measurement quality, not just accuracy. At the earlier 10M
budget (3.6 tokens/param) the model was severely undertrained, and the final PPL
was dominated by random seed — the same architecture could differ by 2 composite
points across seeds, which is larger than most real architectural differences.
At 60M the seed spread is **0.27 points per round** and **0.12 points on the
five-round mean**, so the board actually discriminates.

### The sample-efficiency checkpoint

The 5% checkpoint lands at **step 366** of 7,324 — comfortably past the
100-step warmup. That is a deliberate constraint: a checkpoint *inside* warmup
measures initialisation speed, not convergence speed. At step 366 the reference's
dev PPL is 70.98 against 15.07 at the end of the epoch — a 4.7× range — and a
body that reaches the same PPL in 10% fewer steps gains ~10 sample points
(1.5 composite points), well above the noise floor.

---

## Five rounds, five fresh conversations

Each model gets **five independent runs**, each in a fresh session that knows
nothing of the others. Round *N* uses seed *N−1*. The reported score is the
five-round mean.

This is discipline, not technology. Five versions submitted in one conversation
are five tweaks of one idea, not five independent samples.

**A rejected round is charged the worst value on every axis** (PPL 4096 = the
perplexity of a uniform distribution, compute 0, sample 0). A submission that
crashes does not get to drop the round.

There is one exception, and it belongs to the operator, not the submitter. If a
round is *compromised* — a session was interrupted and resumed, so the round is
no longer a clean single attempt — it can be excluded from the mean on the
record:

```bash
python arena/leaderboard.py score --ai <model> --rounds 1,2,4,5,6
```

`--rounds` takes a count (`5` = rounds 1–5, the default) or an explicit list
(ranges allowed). Excluding a round is a judgement call about run conditions,
never about the score: a round that is merely *bad* stays in. The exclusion is
visible in the command that produced the entry, which is the point — the round
is dropped on the record, not deleted.

---

## Quick start

```bash
git clone https://github.com/X005-0001-0001/ArchArena.git
cd ArchArena

python -m pip install -r requirements.txt

# 1. build the dataset (~10 min, downloads TinyStories, needs ~2.5 GB)
python arena/setup_data.py

# 2. measure the reference baseline (5 seeds, ~12 min on a modern GPU)
python arena/baseline.py

# 3. create a workspace to work in
python arena/make_workspace.py --out ./my_workspace

# 4. edit my_workspace/body.py, then
cd my_workspace
python arena/trial.py --frac 0.05    # fast smoke test (~15 s)
python arena/trial.py                # full one-epoch run (~2.5 min)
```

`trial.py` runs the **exact same code path** as scoring: same shell, same
recipe, same eval. It reports your dev PPL and an estimated score. The real
score uses a hidden validation set you do not have.

### Running a real evaluation

Steps 1–4 above are how *you* work on a body yourself. To put a **model** on the
board, you need the task prompt — the text that turns a coding agent into a
competitor.

**[`PROMPT.md`](PROMPT.md)** is that text. `docs/prompt.md` is the documented
copy with the reasoning behind each part. The payload between `===BEGIN===` and
`===END===` is ASCII-only and contains **no time or pacing vocabulary** — that is
load-bearing, not stylistic (see
[design notes §9](docs/design-notes.md#9-why-there-is-no-time-limit)).

One paste = one round. Five fresh conversations = one model's score.

```bash
# create a round workspace and render the prompt into _PASTE_ME.txt
python arena/run.py new --ai <model-name> --round 1

# paste _PASTE_ME.txt into the model as its ONLY message, then walk away
# when it says DONE, collect its body.py:
python arena/run.py submit --ai <model-name> --round 1

# score it (needs the holdout unsealed)
python arena/leaderboard.py score --ai <model-name>

# repeat rounds 2..5 in fresh conversations, then render the board
python arena/leaderboard.py render
```

`run.py new` fills in `{{AI_NAME}}`, `{{ROUND}}` and `{{WORKSPACE}}`, and bundles
the prompt with the workspace `README.md`, the starter `body.py` and
`arena/refbody.py` so the model can read its way in without being told to.

**Rounds must be independent, and that has to be enforced by the layout.**
Rounds of one model are sibling directories, so from inside `round2` the
previous round's files are one `../round1/` away. `run.py submit` therefore seals
the finished round by default: everything outside the canonical workspace tree
(candidate bodies, experiment logs, `NOTES.md`, `__pycache__`) is moved to
`runs_sealed/<model>/round<N>/`. The evidence is kept; the relative path is
broken. `run.py new` refuses to reuse a workspace that still has residue, and
`leaderboard.py score` warns if two rounds submitted byte-identical bodies. If
you are running rounds yourself and skipping `submit`, seal manually:

```bash
python arena/run.py seal --ai <model-name> --round 1
```

See [design notes §6a](docs/design-notes.md#6a-independence-is-a-precondition-and-v10-did-not-enforce-it)
for why this is a correctness requirement rather than housekeeping.

**The model never scores itself.** Its self-reported dev PPL is compared against
the referee's own measurement and shown in the audit report — a large gap means
the model was fooling itself, which is worth seeing but does not change the score.

### Scoring a submission

```bash
python arena/leaderboard.py score --ai <name>    # needs holdout unsealed
```

The holdout lives in `holdout/` and must be kept out of any agent-reachable
directory. `arena/make_workspace.py` asserts `val.npy`/`audit.npy` are absent
from every workspace it creates.

---

## Repository layout

```
arena/
  paths.py          torch-free path/config constants (parent process never imports torch)
  common.py         the frozen shell, locked recipe, eval, causality probe, guards
  formula.py        the scoring formulas — and nothing else
  refbody.py        the reference 11-layer Transformer (score 100.00)
  trial.py          the agent's workbench (same code path as scoring)
  runner.py         sandboxed child-process scoring
  score.py          per-round aggregation
  leaderboard.py    the board
  run.py            operator helper: new / check / smoke / full / submit / seal / status
  baseline.py       measures the reference baseline
  setup_data.py     TinyStories -> train/dev/val/audit, with cross-split de-duplication
  make_workspace.py builds an agent workspace
  audit.py          post-hoc dev-vs-val honesty report
  shadow.py         end-to-end self-test: 10 adversarial bodies + baseline reproduction
PROMPT.md           the task prompt you paste to a model — one paste = one round
data/
  lock.json         every frozen constant + sha256 of every split
  baseline.json     the measured reference baseline (5 seeds)
  tokenizer.json    the fixed BPE vocabulary
holdout/            val.npy / audit.npy — NEVER inside an agent workspace
docs/               design notes, the annotated prompt
examples/           example bodies
```

---

## A bug worth documenting: cross-split contamination

TinyStories' `train` and `validation` splits are **not disjoint**. Roughly 3.6%
of validation stories also appear in train — the corpus was built by splitting a
generated pool, and duplicates slipped through.

This is not a rare edge case; it *scales with how much of train you use*. With a
10M-token train slice, 0.36% of the validation set overlapped. With 60M it was
**3.60%** — ten times worse — because 60M covers 13% of the corpus instead of 2%.

Left unfixed, 3.6% of the hidden answers would have been in the training data,
and the board would have quietly rewarded memorisation over architecture.

`setup_data.py` therefore excludes from train every story whose normalised text
appears in the validation split (885 stories skipped). Measured after the fix:
**val 0.0000%, audit 0.0000%, dev 0.0008%** 64-token-window overlap (the four
remaining dev windows are common phrases).

This is the kind of defect that is invisible in aggregate metrics and fatal to
the benchmark's meaning. It is checked by a gate on every release.

---

## Honest limitations

- **The hidden set is on the same physical disk as the referee.** It is sealed
  into a directory outside any agent workspace, and the prompt forbids looking
  for it, but it is not physically isolated. Physical isolation requires a
  second machine or removable drive.
- **Custom Triton/CUDA kernels are a FLOP-counting blind spot.** The counter
  sees the graph it is given; hand-written kernels that bypass it are caught by
  the static audit and by a diagnostics consistency check, not by direct
  measurement.
- **Five rounds is not five independent ideas from one model.** It averages
  seed noise; it does not remove the model's systematic style.
- **Perplexity is not capability.** A body that wins here predicts TinyStories
  well. That correlates with general language-modelling competence but is not
  the same thing as reasoning ability. This benchmark measures *architecture
  research skill under a fixed budget*, and should be read that way.

---

## Results

See [`LEADERBOARD.md`](LEADERBOARD.md) for the current board, and
[`releases`](https://github.com/X005-0001-0001/ArchArena/releases) for archived
snapshots (each release gets its own Zenodo DOI).

---

## Citation

```bibtex
@software{archarena,
  title   = {ArchArena: A Benchmark for Neural Architecture Invention},
  author  = {Zeng, Naiqi},
  year    = {2026},
  doi     = {10.5281/zenodo.XXXXXXX},
  url     = {https://github.com/X005-0001-0001/ArchArena},
  license = {MIT}
}
```

Metadata in [`CITATION.cff`](CITATION.cff). Concept DOI in [`DOI.txt`](DOI.txt).

## License

**MIT** — see [LICENSE](LICENSE).

MIT was chosen deliberately. A benchmark is only useful if people run it,
extend it, and build boards on their own hardware. A copyleft licence would
create friction for exactly the adoption this project needs.

---

<p align="center">
  <i>You cannot memorise an answer that does not exist yet.</i>
</p>
