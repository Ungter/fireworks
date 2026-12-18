# Rattle proof — status

Proposal steps 3–4 ("Test the hardest proof first", "Prove selection and fallback").
Everything below is **machine-checked** by AnTT (the proof checker that Rattle
uses); nothing here is assumed or paper-argued.

## Machine-checked so far (AnTT, standalone project `proof/math/`)

Run: `antt check src` from a copy of `proof/math/` at `rattle/examples/certhead-math/`
(mounts in `antt-project.json` point at the rattle checkout). 79 declarations
admitted, 0 rejected, 0 holes.

| theorem | file | statement |
|---|---|---|
| Lagrange identity | `proof/math/src/Lib.antt` | `sqsum xs * sqsum ys ≡ dot xs ys * dot xs ys + lagrange xs ys` |
| Cauchy–Schwarz (squared) | `proof/math/src/Lib.antt` | `dot xs ys * dot xs ys ≤ sqsum xs * sqsum ys` for `length xs ≡ length ys` — bounds the residual terms |
| binary32 tree error | `proof/math/src/Tree.antt` | `tree_error`: `|eval t − exact t| ≤ bound t`, where `eval` rounds every leaf product and every sum to binary32 (uses `RattleFloats.Proofs.Rounding.fl_error`: `|fl x − x| ≤ 2^-24·|x| + 2^-150`) |
| closed-form tree bound | `proof/math/src/Tree.antt` | `bound_le_closed`: `bound t ≤ ((1+u)^depth t − 1)·mag t + (2^depth t − 1)·(1+u)^depth t·e0` with `u = 2^-24`, `e0 = 2^-150` |
| Bernoulli bound for γ | `proof/math/src/Tree.antt` | `Q_bernoulli`/`Q_gamma_mul`: `(1+u)^k·(1 − k·u) ≤ 1` and `((1+u)^k − 1)·(1 − k·u) ≤ k·u` for `k·u < 1` |
| contract γ form | `proof/math/src/Tree.antt` | `gamma_cor`: `(1+u)^k − 1 ≤ (k·u)·inv(1 − k·u)` for `k·u < 1` (via `div_le` + `Order.mul_cancel`) |

83 declarations admitted, 0 rejected, 0 holes.

## In progress

- **Toolchain**: the Rattle compiler is being bootstrapped from source in WSL
  (`~/rattle`, `./bootstrap.sh`; stages 0–5, hours). Until `build/rattle` exists,
  the Rattle-level proofs cannot run.
- **Rattle crate `proof/certhead/`** (sources written, not yet checked):
  - `proxy_dot`: exact INT8×INT16→INT32 accumulation; contract proves no overflow
    for `d ≤ 1024` and codes clamped to ±127 / ±16383 (max partial sum
    2,130,576,384 < 2^31) and `result ≡ dot_sum` in ℤ;
  - `dense_argmax` / `certified_pick`: the certified selection rule (seed rescore,
    tie-preserving survivor filter `upper ≥ score`, lowest-ID tie-break, v/8 dense
    fallback); contract `ensures Argmax z result`;
  - loop invariants in `proofs/Invariants.antt`.
- **Next math steps** (to finish the one-row bound):
  1. ~~`(Q d − 1) ≤ γ_d`~~ — done (`gamma_cor`);
  2. `(P d − 1)·Q d·e0 ≤ tiny = 1e-19` for depth ≤ 37 (numeric);
  3. fp64 norm computation dominates the true norms (`slack = 1+1e-10` vs
     γ_1024(binary64) ≈ 1.1e-13);
  4. radius arithmetic in fp64 (all terms non-negative; relative error ≤ 12·2^-53)
     and centre rounding ≤ 1e-12·|centre|;
  5. composition: `|eval t − centre| ≤ radius`.
- **Rattle build** (once the bootstrap finishes):
  `bazel build //examples/certhead:certhead` proves the crate and discharges
  `IsCompiledFrom` for the resulting x86-64 Linux executable; tests replay the
  contract fixtures (32 misleading candidates, all-zero input).

## How to resume

```sh
wsl -d Ubuntu-24.04 -- bash -lc "tail -3 ~/rattle/bootstrap.log"          # progress
wsl -d Ubuntu-24.04 -- bash -lc "ls ~/rattle/rattle/build/rattle"          # compiler ready?
# math check:
cp proof/math/src/*.antt ~/rattle/rattle/examples/certhead-math/src/
wsl -d Ubuntu-24.04 -- bash -lc "cd ~/rattle/rattle/examples/certhead-math && ~/rattle/rattle/build/cargo/release/antt check src"
# crate check (after bootstrap):
cp -r proof/certhead ~/rattle/rattle/examples/certhead
wsl -d Ubuntu-24.04 -- bash -lc "cd ~/rattle/rattle && PATH=\$HOME/bin:\$PATH bazel build //examples/certhead:certhead"
```
