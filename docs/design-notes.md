# Design notes

The reasoning behind the choices in ArchArena, including the ones that were
reversed after measurement. Written for someone who wants to extend the
benchmark or argue with it.

---

## 1. Why score a network instead of an answer

The unit of measurement is the thing that makes or breaks a benchmark.

If you score **answers**, the answers exist somewhere. They leak, they get
memorised, they get retired. Every mitigation is a losing race: you can hold
out a set, but the set is finite and eventually enters a training corpus.

If you score **a designed artifact**, the artifact space has no boundary.
There is no "test set" of architectures, because the space of possible
architectures is not enumerable and its frontier moves as research advances.

The cost of this choice is that you must *train* the artifact to score it.
That is why ArchArena needs a GPU and why a round takes minutes rather than
seconds. The benefit is that the score is a measurement of a generalising
object, not of a recall.

---

## 2. Why the body and not the whole model

The shell (`wte`, `wpe`, `head`) is frozen so that two submissions differ only
in the part under test. If the embedding were also editable, a submission could
buy PPL with a larger vocabulary or better embeddings — engineering, not
architecture. Freezing the shell also fixes the parameter budget's meaning: the
budget constrains the *architecture*, not the tokenizer.

The interface is deliberately narrow — one function, one shape contract — so
that the space of legal submissions is wide but the space of *confounding
variables* is narrow.

---

## 3. Why three axes

A single perplexity axis has a specific, exploitable failure: **the parameter
budget is fixed but compute is not.** The cheapest path to lower PPL is more
arithmetic per token. In the degenerate case a body can simply run its block
stack three times inside `forward()` — that is extra training disguised as
architecture, and a PPL-only board rewards it.

The compute axis prices this. Two design decisions matter:

- **It is measured in FLOPs, not seconds.** Seconds on a shared GPU vary by 65%
  against the same body. FLOPs are a graph property and repeat bit-identically.
- **Cheaper-than-reference is rewarded, up to a cap of 150.** Without the cap a
  body could win the board by being trivially cheap and bad at the task.

The sample axis exists because two bodies can reach the same final PPL at
different speeds, and the faster one is the better architecture. It is a
*tie-breaker with teeth*, not a primary axis, which is why it carries 15%.

---

## 4. Why 5% for the sample checkpoint

Measured, not guessed. The constraint is that the checkpoint must be **past
warmup** — a checkpoint inside warmup measures how fast the model leaves
initialisation, which is not what "sample efficiency" should mean.

At the 60M-token budget the epoch is 7,324 steps, so 5% is step 366, clear of
the 100-step warmup. The reference's dev PPL there is 70.98 against 15.07 at the
end of the epoch: a 4.7× range. A body that reaches the same PPL in 10% fewer
steps gains ~10 sample points (1.5 composite points), comfortably above the
0.27-point single-round noise floor.

At 25% the reference has already covered 99.2% of its PPL gap; the axis
saturates and every sane body scores ~100. That is why 5%, not 25%.

**The general constraint** is `CKPT_FRAC × n_steps > WARMUP`. Any change to the
training budget must re-check it. A gate enforces this.

---

## 5. Why 60M training tokens

The body has ~2.77M parameters. Chinchilla-style compute-optimal training uses
roughly 20 tokens per parameter, so ~55M.

The earlier 10M-token budget was 3.6 tokens/parameter — severely undertrained.
The consequence was not just a worse model, it was a **worse measurement**: the
final PPL was dominated by the random seed. The same architecture differed by up
to 2 composite points across seeds, which is larger than most real architectural
differences. A benchmark in that regime measures luck.

At 60M (21.7 tokens/param) the seed spread is 0.27 points per round and 0.12 on
the five-round mean. This is the change that made the board discriminating.

---

## 6. Why five rounds, and why a rejected round is charged the worst value

Five rounds average seed noise by √5. That is the only reason for five — it is
not about measuring five different ideas.

A rejected round is charged the worst value on every axis (PPL 4096 = uniform
distribution, compute 0, sample 0) rather than being dropped. If a crash could
be dropped, a submission could submit a body that works 60% of the time and
report only the successes. Charging the worst value makes reliability part of
the score without adding an axis.

---

## 7. The anti-cheat gates, and what they do not cover

The obvious attack on "write a network" is look-ahead: the body sees all 256
positions, so it can shift `h` and read the next token. The causality probe
perturbs the tail of the context and requires the prefix logits to be
bit-identical. It runs before and after training.

Three more gates cover file/network access (static AST + runtime audit hook) and
hidden parameters (recursive tensor walk).

**What is not covered**, stated plainly: `/proc/self/fd` enumeration, `ptrace`,
malicious shared objects, fork bombs, side channels, custom kernels that bypass
the FLOP counter. These require real capability, and their payoff is far below
doing actual architecture work. Requiring Docker would exclude more honest
participants than it would exclude cheaters.

The load-bearing defence is not the sandbox — it is that **the hidden
validation set is not reachable from the agent's environment**. Even a body that
escapes every software sandbox has nothing to read if the data is not there.

---

## 8. Cross-split contamination: the bug that mattered

TinyStories' train and validation splits are not disjoint. About 3.6% of
validation stories also appear in train.

This is a property of the corpus, not of the code, and it is invisible in
aggregate metrics. It also **scales with the training budget**: a 10M-token
train slice overlapped 0.36% of validation; 60M overlapped 3.60%, because 60M
covers 13% of the corpus instead of 2%.

Left unfixed, 3.6% of the hidden answers would have been in the training data
and the board would have rewarded memorisation. The fix is to purge from train
every story whose normalised text appears in the validation split. 885 stories
were skipped.

The lesson generalises: **when you enlarge a dataset, re-run the contamination
check.** Contamination is not a fixed property — it grows with coverage.

---

## 9. Why there is no time limit

Two independent reasons, and either alone would be sufficient.

**It corrupts the measurement.** A model that reads a deadline begins narrating
a countdown in its reasoning and stops early, decoupled from real elapsed time.
It will "spend" three simulated days in a chain of thought that took four
seconds. The score then reflects the model's internal clock, not its
architecture.

**Wall-clock is not a fair comparison axis.** Token throughput varies between
providers and across time of day. Two models doing identical work can differ in
elapsed time by a large factor for reasons unrelated to their output.

Compute efficiency is still scored — via FLOPs, which are deterministic and
provider-independent. The distinction is precise: **arithmetic is priced, wall
time is not.**

---

## 10. Honest limitations

- **The hidden set shares a physical disk with the referee.** Sealed outside
  agent-reachable directories, but not physically isolated.
- **Custom Triton/CUDA kernels can bypass the FLOP counter.** Mitigated by static
  audit and a diagnostics consistency check, not by direct measurement.
- **Five rounds averages seed noise, not model style.** A model that
  systematically favours one family of architectures will show that bias in all
  five rounds.
- **Perplexity is not capability.** A winning body predicts TinyStories well.
  That correlates with general language-modelling competence but is not
  reasoning ability. Read the board as "architecture research skill under a
  fixed budget."
- **TinyStories is a small, simple corpus.** The absolute PPL values are not
  comparable to other benchmarks; only the relative ordering within this fixed
  setup is meaningful.
