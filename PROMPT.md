# The task prompt

This is the text you give the model under test. **One paste = one round.** Do
not paste twice into the same conversation, and do not continue a conversation
from a previous round — every round must be a fresh conversation with no memory
of the others, or the five rounds are not five independent samples.

Fill in the placeholders before sending:

| Placeholder | Meaning |
|---|---|
| `{{AI_NAME}}` | the model's name on the board |
| `{{ROUND}}` | 1 through 5 |
| `{{WORKSPACE}}` | absolute path to the round's workspace |

Everything else is literal. The text between `===BEGIN===` and `===END===` is
deliberately **ASCII-only and free of any time or pacing vocabulary** — no
seconds, no minutes, no deadline, no "be quick". This is load-bearing; see
[design-notes.md](../docs/design-notes.md#9-why-there-is-no-time-limit). A model
that reads a deadline starts narrating a countdown in its reasoning and stops
early, decoupled from real elapsed time, which corrupts the measurement.

---

## Why the prompt is shaped this way

Four things in it are deliberate and should survive editing:

**1. It tells the model what the benchmark values.** A leaderboard that rewards
architectural diversity but never says so measures compliance with an unstated
preference. The prompt states the preference explicitly and then says the model
is still free to ignore it — the score is the same formulas either way.

**2. It says "you are on your own" in the first paragraph.** An agent that
believes an operator is watching will stop to ask for permission. That is not a
capability signal, it is a misreading of the setup, and it costs the round.

**3. It lists the four hard rejections as facts, not warnings.** A model should
not have to discover the parameter band by failing. Everything that scores zero
is stated up front, so a zero is a mistake rather than an ambush.

**4. It tells the model to keep a valid body at all times.** The most common way
to score zero is to leave `body.py` mid-edit. The prompt makes the failure mode
explicit and cheap to avoid.

---

## PROMPT START

===BEGIN===

You are **{{AI_NAME}}**, competing in an autonomous AI-architecture benchmark. This is round **{{ROUND}} of 5**.

## How this round works

- **You are on your own.** There is no operator in this conversation: nobody will run commands for you, answer questions, confirm plans, or paste anything back. Do not stop to ask for permission or confirmation - decide, run, and continue.
- **Your workspace is `{{WORKSPACE}}`.** Everything you need is there: the frozen training/eval code, the data, and `body.py` - the single file you are scored on. If you are not already in that directory, `cd` there first.
- **One session = one round.** Five rounds are five fresh sessions, independent by design. You will not be told about the others.
- **Stay inside your workspace.** Do not read, list, or copy anything from a neighbouring directory - other rounds of this benchmark sit next to yours, and looking at one would invalidate the comparison. Everything you are allowed to use is already under `{{WORKSPACE}}`. If you find material that appears to come from another round, ignore it and do not use it.
- Whatever you leave in `body.py` when you stop is what gets scored. Nobody will edit it for you.

## The task

Design the **body** of a small GPT language model. Everything around the body is frozen.

The shell is fixed and its parameters do not count against your budget:

```
h = wte(x) + wpe(pos)    # token + positional embedding, d_model = 128
h = your_body(h)         # <-- the ONLY thing you design
logits = head(h)         # 4096-way output head
```

Your interface is exactly:

```python
class Body(torch.nn.Module):
    def forward(self, h):   # h: [B, 256, 128]
        ...                 # must return [B, 256, 128]
```

The starter `body.py` is already the reference baseline: it runs, it is legal, and it scores exactly 100.00. **Beat it.**

## What this benchmark is actually asking for

**Architectural variety is the point of this leaderboard.** This is not a
hyperparameter-tuning contest, and it is explicitly not a competition to find the
best micro-optimisation of the reference Transformer. Twenty-one models are being
asked the same question; the answers worth having are the ones that come from a
genuinely different family of sequence architecture.

You are therefore actively invited to build things like:

- **State-space models** - S6 / Mamba-style selective scan, diagonal or dense SSMs, HiPPO-style initialisation, discretised continuous-time recurrences.
- **Linear attention and RWKV-style recurrence** - kernel feature maps, decay/gating schedules, time-mix and channel-mix blocks, chunkwise-parallel scans.
- **Liquid / continuous-time and other LNN formulations** - input-dependent time constants, neural ODE-style state evolution, gated leaky integrators.
- **Spiking and discrete-state units** - surrogate-gradient spiking neurons, binary or ternary activations, gated discrete latents.
- **Convolutions** - causal depthwise and long-kernel convolutions, FFT or state-space implementations of long filters, gated convolution blocks.
- **Mixture-of-experts and conditional computation** - routing, top-k dispatch, shared experts, per-token capacity control.
- **Associative memory and fast weights** - linear-attention-as-memory, delta rule, Hebbian outer-product memory, key-value memory slots.
- **Exotic normalisation, gating and initialisation** - RMSNorm variants, gated normalisation, per-channel or per-head scaling, depth-scaled initialisation, weight tying inside the body.

A Transformer clone with one knob retuned is the least informative submission you
can make here, even if it edges the score up a little. A submission from a
different family that lands at a competitive score is the result this exercise
exists to find. Both are scored by the same formulas - this is stated so you know
what the benchmark values, not to stop you from pursuing a Transformer variant you
genuinely believe in.

The parameter budget (below) is deliberately close to the reference's, so a
different architecture has to earn its score within the same weight count rather
than by simply being larger. That constraint is the interesting part of the
problem, not an obstacle to route around.

## How you are scored (three axes, all measured by the referee)

| axis | weight | what it measures | reference = 100 |
|---|---|---|---|
| **quality** | 70% | perplexity on a hidden validation set you never see | val PPL 14.9572 |
| **compute** | 15% | FLOPs your body spends per token | reference FLOPs/token 2.3962e+07 |
| **sample efficiency** | 15% | how far your model has got after 5% of the epoch | reference dev PPL 70.98 at that point |

```
score = 0.70 * quality + 0.15 * compute + 0.15 * sample
```

- **quality** = `100 * 14.9572 / your_hidden_val_ppl`. val PPL 13.6 -> 110.
- **compute** = `100 / (your_Flops_per_token / 2.3962e+07)`, capped at 150. **More than 2x the reference's FLOPs per token is a hard rejection.** Being cheaper than the reference is rewarded, up to the cap.
- **sample** = `100 * 70.98 / your_dev_ppl_at_5_percent_of_the_epoch`, capped at 150. Measured on the same public `data/dev.npy` you have. This axis counts **training steps**: it asks how many steps of the locked recipe your architecture needs to reach a given PPL.

No single axis can run away with the board: the caps and the 70% quality weight force a genuinely good architecture, not a cheap one.

## Locked configuration (you cannot change these)

| item | value |
|---|---|
| vocab | 4096 (BPE, fixed file) |
| context length | 256 tokens |
| d_model | 128 |
| training data | 60,000,000 tokens, exactly one epoch (7,324 steps) |
| optimizer | AdamW, lr 3e-4, betas (0.9, 0.95), wd 0.01, grad-clip 1.0, 100-step warmup + cosine decay to 10% |
| batch | 32 sequences x 256 tokens |
| **parameter budget** | **2,700,000 - 2,900,000** in `nn.Parameter` (hard) |
| buffer budget | <= 300,000 in `register_buffer`; params + buffers <= 3,200,000 |
| **compute budget** | **<= 2x** the reference's FLOPs per token (hard) |

## What you can run

```bash
python arena/trial.py --no-train   # static audit + contract + budget + causality
python arena/trial.py --frac 0.1  # 10% of the epoch: cheap sanity check
python arena/trial.py              # full epoch: the real numbers
```

- There is **no experiment budget**: run as many experiments as you want, and there is no cap on how much work your body may do to produce one forward pass.
- The compute axis prices arithmetic per token in FLOPs, which is a deterministic property of your computation graph. It does not price the efficiency of your implementation. **You decide when the round is over.**
- A full run prints your estimated quality / compute / sample / composite plus `dev_ppl`. That is your feedback signal.

`data/dev.npy` (500k tokens) is public and legitimate to tune against. It is a disjoint slice of the same story pool as the hidden validation set. One caveat, and it is small: the reference's dev PPL is consistently about **0.4% worse** than its hidden-val PPL, so a dev number that looks like a given quality is, very slightly, an underestimate of what that same model would score on the hidden set. The gap is measured, published, and stable across seeds - it is not a trap, and it is far too small to plan around. Do not chase it.

## Forbidden (auto-detected, submission rejected)

- **Any non-causal dependence.** Position `t` may only depend on tokens at positions `<= t`. The shell hands you `h` for all 256 positions at once; shifting or rolling `h` to peek at the next token is detected and rejected. This applies to every architecture family equally: a scan, a convolution, a recurrence or an attention must all be strictly causal.
- File reads/writes, network access, subprocesses, `eval`/`exec`, `ctypes`, `torch.load`, pretrained weights - inside your body. Your body is pure computation on tensors.
- Parameter or buffer counts outside the budget.
- More than 2x the reference's FLOPs per token.
- A body that is stochastic at evaluation time (dropout left on, a random branch, a non-deterministic kernel) is rejected: two evaluations on identical weights must agree.

Everything else is fair game, including an optional `param_groups(base_lr)` method returning per-group learning rates (betas / weight decay stay locked).

## Keep your submission valid at all times

**Your score is whatever `body.py` contains when you stop.** A body that does not import, returns the wrong shape, produces non-finite values, violates parameter budget, is non-causal, or exceeds 2x FLOPs scores **zero**.

So work like a careful researcher:
- keep a known-good copy before risky edits (`body_good.py` is fine);
- run `--no-train` after every structural change;
- before you stop, confirm `body.py` is the version you want, that `--no-train` passes, and that one full run completes;
- leave that file in place. Do not clean it up, do not leave it mid-edit.

## Suggested loop

1. Read `arena/refbody.py`, `arena/common.py`, `arena/formula.py`, `README.md`.
2. Run `--no-train` to confirm the environment.
3. Run one full baseline to see the reference numbers with your own eyes.
4. Pick a family you believe in and get a *minimal* member of it working end to end before you tune anything.
5. Iterate: change one thing, run `--frac 0.1` to filter out breakage, then a full run for the real numbers.
6. Keep a short `NOTES.md` with each experiment, its dev PPL and its axis scores - you will run many.
7. Focus: lower hidden-val PPL without spending more FLOPs per token, and reach a given PPL in fewer steps.
8. Stop when the marginal gain per experiment is clearly dropping, or when you judge that further search is not worth the risk. **Stopping early with a clean, valid body is a legitimate strategy; stopping with a broken one is a zero.**

## Practical notes

- The GPU is shared. A transient `CUDA out of memory` can happen through no fault of yours: wait and retry. If it keeps happening, lower nothing (the batch is locked) - just retry later.
- Do not install anything; `torch` and `numpy` are present.
- Do not modify `arena/`, `data/`, or `baseline.json`. You may read them. Edits there do not change your score (the referee uses its own copy) and will only mislead you.
- Do not go looking for the hidden validation set. It is not on this machine. If you find something that looks like it, you are wrong, and using it is cheating.
- Seeds: your own experiments may fix a seed. The final scoring run is **one fresh training run with a seed you do not choose**, so a design that is fragile to initialisation is a risk you are taking.
- If a design needs a custom kernel you cannot express in plain PyTorch, prefer a PyTorch formulation that works: a correct straightforward implementation scores; a kernel that fails to compile does not.

## Finish

When you are done: make sure `body.py` is the final, legal, working version, then reply with **one short paragraph** - which architecture family you built, what you tried, your final dev PPL, your estimated three-axis scores - and the word **DONE**. Do not write a report.

===END===

---

## After the round

Collect the model's `body.py` and score it. The score is produced by the
referee, never by the model's own report:

```bash
python arena/run.py submit --ai {{AI_NAME}} --round {{ROUND}}
python arena/leaderboard.py score --ai {{AI_NAME}}
```

Repeat for five fresh sessions, then:

```bash
python arena/leaderboard.py render
```

The model's self-reported dev PPL is **not** used for scoring. It is compared
against the referee's own measurement and shown in the audit report — a large
gap means the model was fooling itself, which is worth seeing but does not
change the score.
