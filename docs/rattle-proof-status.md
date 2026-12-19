# Rattle proof — status

Proposal steps 3–4 ("Test the hardest proof first", "Prove selection and fallback").
Everything below is **machine-checked** by AnTT (the proof checker that Rattle
uses); nothing here is assumed or paper-argued.

## Machine-checked so far (AnTT, standalone project `proof/math/`)

Run: `antt check src` from a copy of `proof/math/` at `rattle/examples/certhead-math/`
(mounts in `antt-project.json` point at the rattle checkout). Lib 18, Tree 106,
Norm 62, Ref 46, Comp 36 — 268 declarations admitted, 0 rejected, 0 holes.

| theorem | file | statement |
|---|---|---|
| Lagrange identity | `proof/math/src/Lib.antt` | `sqsum xs * sqsum ys ≡ dot xs ys * dot xs ys + lagrange xs ys` |
| Cauchy–Schwarz (squared) | `proof/math/src/Lib.antt` | `dot xs ys * dot xs ys ≤ sqsum xs * sqsum ys` for `length xs ≡ length ys` — bounds the residual terms |
| binary32 tree error | `proof/math/src/Tree.antt` | `tree_error`: `|eval t − exact t| ≤ bound t`, where `eval` rounds every leaf product and every sum to binary32 (uses `RattleFloats.Proofs.Rounding.fl_error`: `|fl x − x| ≤ 2^-24·|x| + 2^-150`) |
| closed-form tree bound | `proof/math/src/Tree.antt` | `bound_le_closed`: `bound t ≤ ((1+u)^depth t − 1)·mag t + (2^depth t − 1)·(1+u)^depth t·e0` with `u = 2^-24`, `e0 = 2^-150` |
| Bernoulli bound for γ | `proof/math/src/Tree.antt` | `Q_bernoulli`/`Q_gamma_mul`: `(1+u)^k·(1 − k·u) ≤ 1` and `((1+u)^k − 1)·(1 − k·u) ≤ k·u` for `k·u < 1` |
| contract γ form | `proof/math/src/Tree.antt` | `gamma_cor`: `(1+u)^k − 1 ≤ (k·u)·inv(1 − k·u)` for `k·u < 1` (via `div_le` + `Order.mul_cancel`) |
| closed form ≤ γ·mag + e0-term | `proof/math/src/Tree.antt` | `closed_le_gamma`: `closed t ≤ (D·u)·inv(1 − D·u)·mag t + (P D − 1)·Q D·e0` for `depth t ≤ D` |
| numeric facts at D = 37 | `proof/math/src/Tree.antt` | `d37_lt`, `d37_half`, `Q37_le_two`, `tiny_num`: `2^38·2^-150 ≤ 10^-19` (machine-checked by the reals solver) |
| **one-row reference error** | `proof/math/src/Tree.antt` | `row_bound37`: `\|eval t − exact t\| ≤ γ₃₇·mag t + 10^-19`, `γ₃₇ = 37u·inv(1−37u)`, for any reduction tree of `depth t ≤ 37` (covers `d ≤ 1024`) |
| fp64 accumulator, one step | `proof/math/src/Norm.antt` | `step_close`: `\|accStep acc a − (acc + a²)\| ≤ u64(2+u64)(acc + a²) + (2+u64)·e0₆₄` |
| fp64 accumulator, whole fold | `proof/math/src/Norm.antt` | `fold_close`: `\|normAcc acc xs − (acc + sqsum xs)\| ≤ 4k·u64·T + 4k·e0₆₄·(1+u64)^k` for `k = length xs`, `k·u64 ≤ 1/8`, `acc + sqsum xs ≤ T` |
| accumulator bounds | `proof/math/src/Norm.antt` | `acc_crude`/`acc_low`: `normAcc 0 xs` within `3·sqsum + 2·C64` and above `sqsum·(1 − 2^-38) − 2^-1000` (for the domain `VecOk`, `d ≤ 1024`) |
| root bound | `proof/math/src/Norm.antt` | `root_sq_ge`: `x − 2^-2240 ≤ root x·root x` for `0 ≤ x ≤ 2^52` |
| rounded sqrt | `proof/math/src/Norm.antt` | `sqrt_dom`: `x·(1 − 2^-52) − 2^-1040 ≤ (fl64(root_to_round x))²` for `2^-299 ≤ x ≤ 2^52` |
| **stored norm dominates** | `proof/math/src/Norm.antt` | `norm_dominates`: `sqsum xs ≤ normVal xs·normVal xs` for any `VecOk` list of length ≤ 1024 — the fp64 squares → sequential sum → correctly rounded sqrt → ×slack chain, all rounding included |
| **the composition** | `proof/math/src/Comp.antt` | `row_bound`: given the reference tree error, the five norm bounds, the centre rounding (`\|center − dot wq xq\| ≤ 1e-12·\|center\|`) and the radius bound (`bracket·(1+2^-35) + 2^-112 ≤ R`), then `\|eval t − center\| ≤ R` — the full triangle chain with `abs_dot_le` (Cauchy–Schwarz) for both quantization residuals |
| **centre rounding** | `proof/math/src/Comp.antt` | `centre_close`: for `center = fl64(proxyDot · fl64(sx · sw))` with `\|proxyDot\|` an integer or 0 and both scales fp32-magnitude or 0, `\|center − sw·sx·proxyDot\| ≤ 1e-12·\|center\|` |
| **fp64 radius chain** | `proof/math/src/Comp.antt` | `radius_dominates`: the 9-step fp64 chain (`rad0`…`radR`, mirroring `src/certhead/head.ts`) satisfies `bracket·(1 + 2^-35) + 2^-112 ≤ R` |
| **reference reduction modelled** | `proof/math/src/Ref.antt` | `refTree` = the contract §2 reduction (32 lanes × FMA chains over blocks, `(a+b)+(c+e)`, then 8→4→2→1); `refTree_exact = dot w x`, `refTree_mag = Σ\|w_i x_i\|`, `refTree_depth = d/32 + 5`; `ref_bound`: the reference FP32 score satisfies `close (γ₃₇·Σ\|w_i x_i\| + 2^-112) z (dot w x)` |
| **certified row bound** | `proof/math/src/Comp.antt` | `row_certified`: for a supported row/vector in the contract domain, `\|eval (refTree w x m) − center\| ≤ radR γ₃₇ ‖w‖ ‖w−ŵ‖ ‖x‖ ‖ŵ‖ ‖x−x̂‖ center` — the whole chain assembled |

`antt check src`: Lib 18, Tree 106, Norm 62, Ref 46, Comp 36 — 268 declarations admitted, 0 rejected, 0 holes.

## Rattle crate `proof/certhead/` — **proven** with the bootstrapped compiler

The Rattle compiler was bootstrapped from source (stages 0–5, stages 4/5
byte-identical, `build/rattle`). All goals are answered; the full build and the
tests pass:

```
bazel build //examples/certhead:certhead            # exit 0: library proven
bazel build //examples/certhead/app:certhead_app    # exit 0: verdict + verified binary
bazel test  //examples/certhead:certhead_test       # PASSED (2 fixture tests)
./bazel-bin/examples/certhead/app/certhead_app      # exit 0
```

| function | proven contract |
|---|---|
| `proxy_dot` | exact INT8×INT16→INT32 accumulation: no i32 overflow for `d ≤ 1024` with codes clamped to ±127/±16383 (max partial sum 2,130,576,384 < 2^31), `result ≡ dot_sum` in ℤ; `loop-index-preserved` + `returns` |
| `dense_argmax` | `ensures Argmax z result`: lowest-ID argmax over the prefix (`loop-index-preserved`) |
| `certified_pick` | `ensures Argmax z result` for the certified rule (seed rescore, tie-preserving `upper ≥ score` filter, lowest-ID tie-break, v/8 dense fallback): both `count + 1` overflow goals, `count-preserved` (survivor-count induction), `scan-init`, `scan-preserved` (5-case branch), `returns` |

The overflow obligations of `acc += a * b` inside `proxy_dot` are discharged by
the automatic tactic from the loop invariant; the answers live in
`proofs/Proxy.antt`, `proofs/Argmax.antt`, `proofs/Pick.antt` (helpers:
`dot_sum-snoc`, `absle_parts`/`absle_mul`, `leℤ_trans`/`ltℤ_trans_lt`, …).
The binary `app/` is a `#[total]` driver that calls `certified_pick` on a
concrete tie fixture and returns 0; its verdict is the backend's
`IsCompiledFrom` theorem for the produced x86-64 Linux executable.

### Scope of the claim

This proves the **selection layer** (integer accumulation + certified pick over
given scores and upper bounds). The one-row **bound** (that `upper_i` covers
the reference FP32 score) is the AnTT math in `proof/math/`: the reference
tree error (`row_bound37_112`), the fp64 norm domination (`norm_dominates`),
the centre rounding (`centre_close`), the fp64 radius chain
(`radius_dominates`) and the composition (`row_bound`).

- **Proof checklist** (steps 3–4 of the proposal):
  1. ~~`(Q d − 1) ≤ γ_d`~~ — done (`gamma_cor`);
  2. ~~`(P d − 1)·Q d·e0 ≤ tiny = 1e-19` for depth ≤ 37~~ — done (`closed37`, `row_bound37`);
  3. ~~fp64 accumulator error of the norm fold~~ — done (`fold_close` in `Norm.antt`);
  4. ~~fp64 norm computation dominates the true norms~~ — done (`norm_dominates`: accumulator bounds `acc_low`/`acc_crude`, root bound `root_sq_ge`, rounded sqrt `sqrt_dom`, slack multiply);
  5. ~~radius arithmetic in fp64 and centre rounding~~ — done (`radius_dominates`, `centre_close`);
  6. ~~composition: `|eval t − centre| ≤ radius`~~ — done (`row_bound`);
  7. ~~the modelling link `eval t` / `dot w x` / `mag t` for the reference FP32
     reduction~~ — done (`Ref.antt`: `refTree`, `refTree_exact`, `refTree_mag`,
     `refTree_depth`, `ref_bound`; assembled in `row_certified`);
  8. the Rattle kernel refinement: show the running code computes these values
     (the quantization, norm, centre, radius and upper-bound code paths, and the
     correspondence with the modelled quantities).

Notes (found while wiring the composition):
- the JS literal `1e-19` is a binary64 slightly **below** 1/10^19; the sharp tree e0
  term is `2^-112` (`row_bound37_112`), so `TINY = fl64(1e-19) ≥ 2^-112` holds with
  room to spare — the composition uses the `2^-112` form.
- the JS literal `1.0000000001` is the double `1 + 1.0000000827e-10`; with the fp64
  roundings on the radius chain the guaranteed factor is `1 + 2^-35` (still ≥ 1), so
  `row_bound` and `radius_dominates` use `(1 + 2^-35)`.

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
