# Certified greedy decoding · prototype experiment report

Measurements behind `proposal-04-certhead.md`. Scope: **empirical** —
single-thread CPU, batch 1; paired sweep means in ms per generated token.
The measurements here are not a guarantee; the machine-checked part is the
row-bound arithmetic and FMA reference model in `proof/math/` (AnTT) plus the
selection layer in `proof/certhead/` (Rattle) — see `docs/rattle-proof-status.md`
for what is proved and the model links that remain open.

## What ran

| | |
|---|---|
| Machine | Intel Core i7-13700K, WSL2 Ubuntu 24.04, logical CPU 2 |
| Compiler | g++ 13.3.0 `-std=c++20 -O3 -mavx2 -mfma -mf16c -ffp-contract=off -Wall -Wextra -fPIC -shared` |
| Runtime | Python 3.12.3, torch 2.8.0+cpu, transformers 4.57.6, numpy 2.3.5 |

Three public models at pinned revisions (see `MODELS` in `experiments/certhead.py`):

| Model | Revision | Head shape | Positions |
|---|---|---|---|
| EleutherAI/pythia-14m | `cf967c0a` | 50304 × 128 | 16 prompts × 24 steps |
| HuggingFaceTB/SmolLM2-135M | `93efa2f0` | 49152 × 576 | 16 prompts × 24 steps |
| Qwen/Qwen2.5-0.5B | `060db649` | 151936 × 896 | 16 prompts × 8 steps |

**Method.** `experiments/certhead.cpp` builds, per model, a packed copy of the
output projection (FP16 for Pythia, BF16 for SmolLM2/Qwen — packing exactness
is checked at load) plus an INT8 proxy row copy with per-row scale and residual
norms. The reference is that file's own packed FP32 FMA reduction, not
`torch.matmul`. At every generated position the harness:

1. decodes one step with the transformer body (torch, fp32, one thread) and
   takes the last hidden vector;
2. scores all rows with the INT8 proxy plus a certified upper bound (row and
   activation residual norms, FP32 reduction-error gamma, guard terms);
3. rescores the proxy winner with the reference scorer, keeps every row whose
   upper bound is **≥** that score (ties included), rescores survivors,
   lowest token ID wins; if more than ⅛ of the vocabulary survives it runs
   the dense scorer instead.

Baseline tokens come from the reference dense scorer. `torch_mv_disagreements`
counts positions where `torch.mv(head, h).argmax()` differed from the packed
reference — 0 on all three models.

## Results — INT8 proxy (`w8`)

| Model | Proxy seed wrong | Decision errors | Row bound checks | Worst bound use | Survivors p50/p95/max | Mean survivors | Fallbacks |
|---|---:|---:|---:|---:|---|---:|---:|
| Pythia-14M | 5/384 | 0/384 | 19,316,736 | 43.5% | 1 / 3 / 4 | 1.27 | 0 |
| SmolLM2-135M | 10/384 | 0/384 | 18,874,368 | 19.7% | 1 / 7 / 28 | 2.54 | 0 |
| Qwen2.5-0.5B | 0/128 | 0/128 | 19,447,808 | 16.8% | 1 / 5.65 / 21 | 2.02 | 0 |

"Row bound checks" = positions × vocabulary rows where
`center − radius ≤ reference ≤ center + radius` held. "Worst bound use" = max
over rows of `|reference − center| / radius`.

### Timing (medians of paired sweeps)

| Model | Dense ms/tok | Screened ms/tok | Head speedup | torch.mv ms/tok | Loop dense | Loop screened | Loop gain |
|---|---:|---:|---:|---:|---:|---:|---:|
| Pythia-14M | 0.298 | 0.235 | 1.27× | 1.09 | 2.16 | 1.81 | +18.8% |
| SmolLM2-135M | 3.24 | 1.72 | 1.89× | 4.62 | 27.76 | 25.16 | +10.5% |
| Qwen2.5-0.5B | 14.40 | 7.93 | 1.82× | 18.72 | 82.89 | 75.87 | +9.3% |

Full-loop numbers include prompt processing and the screened path's fallback
check, exclude loading and proxy construction. Raw sweeps:
`experiments/certhead-results.json`.

## The 4-bit body experiment

The certificate covers the head step only: it assumes the body produced the
hidden vector. To measure how fragile that is, every `torch.nn.Linear` in the
body was row-wise quantized and the same prompts replayed with forced
reference tokens:

| Body quantization | Changed decisions / 896 positions | Prompts affected |
|---|---:|---:|
| INT8 body | 30 | 22/48 |
| INT4 body | 362 | 45/48 |

With an INT4 body even the untouched original head answers differently at 362
of 896 positions — the guarantee is about the head step, not the model.

## TypeScript port and web demo

`src/certhead/` ports the contract to TypeScript (same accumulation order, same tie rules —
see `docs/contract.md`). The TS lane step `Math.fround(acc + w*x)` is double-rounded and is
not bit-identical to the C++ FMA oracle: a binary64 sum on a binary32 midpoint can differ
from `fmaf` by one binary32 ulp and flip a tie. On the pythia-14m fixtures it reproduces this
report's harness statistics exactly: 0/384 screened-vs-dense disagreements, 5 seed errors
rescued, mean 1.27 rows rescored (max 4), 0 fallbacks, worst bound use 38.3% on the audited
subset (43.5% over the full 19.3M row checks in the C++ run). The browser demo replays the
same 384 positions, runs the pythia-14m body in TypeScript (384/384 reference tokens
reproduced) and measures its own timings client-side — see `README.md`. The machine-checked
row bound is for the FMA reference (`dense_dot`), not for the TS double-rounded scorer.

## What is not claimed

- Not lossless INT8 compression of the whole model: the body and its cache are
  untouched, and body changes can change the head's input.
- No proof yet that the **running** kernel computes valid bounds. The row-bound
  arithmetic and the FMA reference-reduction model are machine-checked in AnTT
  (`proof/math/`: tree error at γ(m+5), fp64 norms, centre rounding, fp64 radius
  chain, `refTree`, `row_certified`) and the selection layer is proved in Rattle
  (`proof/certhead/`). `row_certified` is conditional on the model links listed in
  `docs/rattle-proof-status.md` (rounded fp64 literals vs the exact-rational model,
  the runtime γ rounding, and the comparison-preserving float bridge to the i64
  pick). It models the C++ FMA reference, not the TS double-rounded scorer (see
  `docs/contract.md` §2). The refinement link from the running
  quantization/norm/radius code to that model is the remaining step.
- 896 positions, one machine, three small models, batch 1, CPU only. No GPU,
  batch, or training claims.

## Reproduction

Linux/WSL x86-64 with AVX2/FMA/F16C, g++, Python 3.12:

```sh
g++ -std=c++20 -O3 -mavx2 -mfma -mf16c -ffp-contract=off -Wall -Wextra -fPIC -shared \
    experiments/certhead.cpp -o build/certhead.so

# local fixtures only, no model download
python experiments/certhead.py --lib build/certhead.so --cache cache --test-only

# default set: Pythia-14M and SmolLM2-135M (downloads pinned revisions)
python experiments/certhead.py --lib build/certhead.so --cache cache --download

# add Qwen2.5-0.5B
python experiments/certhead.py --lib build/certhead.so --cache cache --download \
    --model Qwen/Qwen2.5-0.5B
```

Run Python without `-O` — validation uses assertions. Tuning flags:
`--steps`, `--rounds`, `--live`, `--skip-body`. Each run prints one JSON line
per model.
