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

## Rattle crate `proof/certhead/` — built with the bootstrapped compiler

The Rattle compiler was bootstrapped from source (stages 0–5, stages 4/5
byte-identical, `build/rattle`). The crate is checked with
`bazel run //examples/certhead:certhead.dev -- --only <fn>`; a full
`bazel build //examples/certhead:certhead` gives the verdict once every goal is
answered.

| function | goal | status |
|---|---|---|
| `proxy_dot` | `loop-index-preserved`, `returns` | **proven** (dev trial passes) — no i32 overflow for `d ≤ 1024` with codes ±127/±16383, `result ≡ dot_sum` |
| `dense_argmax` | `loop-index-preserved` | **proven** — loop invariant: lowest-ID argmax over the prefix |
| `certified_pick` | `overflow_add-count`, `overflow_add-count-2`, `scan-init` | **proven** |
| `certified_pick` | `count-preserved`, `scan-preserved`, `returns` | open — the survivor-count induction, the scan invariant step (4-way branch), and `Argmax z scan.best` at loop exit |

The overflow goals of `acc += a * b` inside `proxy_dot` (and the `count + 1`
checks) are discharged by the automatic tactic from the loop invariant; the
answers live in `proofs/Proxy.antt`, `proofs/Argmax.antt`, `proofs/Pick.antt`.

- **Next math steps** (to finish the one-row bound):
  1. ~~`(Q d − 1) ≤ γ_d`~~ — done (`gamma_cor`);
  2. `(P d − 1)·Q d·e0 ≤ tiny = 1e-19` for depth ≤ 37 (numeric);
  3. fp64 norm computation dominates the true norms (`slack = 1+1e-10` vs
     γ_1024(binary64) ≈ 1.1e-13);
  4. radius arithmetic in fp64 (all terms non-negative; relative error ≤ 12·2^-53)
     and centre rounding ≤ 1e-12·|centre|;
  5. composition: `|eval t − centre| ≤ radius`.

## How to resume

```sh
# math check:
cp proof/math/src/*.antt ~/rattle/rattle/examples/certhead-math/src/
wsl -d Ubuntu-24.04 -- bash -lc "cd ~/rattle/rattle/examples/certhead-math && ~/rattle/rattle/build/cargo/release/antt check src"
# crate dev loop / full build:
cp -r proof/certhead/* ~/rattle/rattle/examples/certhead/
wsl -d Ubuntu-24.04 -- bash -lc "cd ~/rattle/rattle && PATH=\$HOME/bin:\$PATH bazel run //examples/certhead:certhead.dev -- --only certified_pick"
wsl -d Ubuntu-24.04 -- bash -lc "cd ~/rattle/rattle && PATH=\$HOME/bin:\$PATH bazel build //examples/certhead:certhead"
```
