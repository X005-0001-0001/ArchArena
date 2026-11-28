# Examples

Two starting points, chosen to make a specific point: **the answer space is not
"Transformer variants."**

| File | Family | Params | Notes |
|---|---|---|---|
| `01_reference_transformer.py` | attention | 2,769,008 | the reference itself; scores exactly 100.00 |
| `02_gated_causal_conv.py` | gated convolution | 2,791,872 | zero attention, zero recurrence, zero state |

Both pass every static gate (contract, parameter budget, causality). Try either:

```bash
python arena/trial.py --body examples/01_reference_transformer.py --no-train
python arena/trial.py --body examples/02_gated_causal_conv.py --frac 0.05
```

## What else is legal

The only hard constraints are the four gates (causality, static audit, sandbox,
parameter budget) plus the FLOP cap. Within those, everything is fair game:

- **State-space models** — Mamba-style selective SSM, S4D, diagonal linear RNN
- **Linear attention** — RWKV-style, RetNet-style decay, gated linear attention
- **Liquid / continuous-time** — LNN-style ODE-inspired cells
- **Spiking** — LIF/SFA neurons with surrogate gradients
- **Convolution** — causal depthwise, FFT-based, long kernels
- **Mixture of experts** — sparse routing, top-k gating
- **Fast weights** — outer-product memory, Hebbian-style updates
- **Hybrids** — attention in some layers, conv or SSM in others
- **Recurrence** — any causal recurrent cell with truncated BPTT
- **Normalisation** — RMSNorm, QK-norm, none at all
- **Parameterisation** — weight tying, custom init, per-layer learning rates via
  the optional `param_groups(base_lr)` method

The parameter budget is the binding constraint. Anything that lands in
[2,700,000, 2,900,000] `nn.Parameter` and stays under 2.0× the reference's
FLOPs/token is a legal submission.

## A note on what wins

The compute axis rewards being *cheaper* than the reference, up to a cap of 150.
So a body that reaches a similar PPL with fewer FLOPs per token scores well on
two axes at once. That is the intended incentive: **efficiency is part of
architecture quality**, not a separate concern.

The sample axis rewards converging faster. A body that reaches the reference's
5% checkpoint PPL in fewer steps gains there.

Beating the reference on quality alone requires a genuinely better architecture
at the same budget — which is the hard part, and the point.
