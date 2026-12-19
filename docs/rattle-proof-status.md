# Rattle proof — status

Proposal steps 3–4 ("Test the hardest proof first", "Prove selection and fallback").
Every statement in the tables below is **machine-checked** by AnTT (the proof
checker that Rattle uses). What is *not* machine-checked is the link from the
running code to the model — see "Open model links" below; `row_certified` is
conditional on those links.

## Target: LFM3-1.7B — contract v2 covered (width 2,048, INT6, D ≤ 69)

The [proposal](proposal-04-certhead.md) targets greedy text decoding with a packed INT4 body,
a tied BF16 embedding/output matrix and a packed INT6 screen. Contract v2 (`docs/contract.md`
§9) and the checks below now cover the 128,000 × 2,048 LFM3 head; the earlier width-1,024
limit is the v1 case of the same proofs.

Done for v2:

- **Integer dot:** `proxy_dot6` in `proof/certhead/src/lib.rt` — packed INT6 code limit 31,
  activation limit 16,383, `d ≤ 2048`, worst partial sum 1,040,123,904 < 2^31, exact
  `dot_sum`; proofs in `proofs/Proxy.antt` + `proofs/Invariants.antt` (invariant
  `AbsLe (index * 31 * 16383)`). The TS/C++ loaders reject INT8 at 2,048 (`d·127·16383`
  overflows INT32) — see `proxyFitsInt32` / `create_head`.
- **Reference score:** `proof/math` at D = m + 5 ≤ 69 and width ≤ 2,048: `row_boundD69`
  with tail 2^-80 (from `e0_tail_69`, `Q69_le_two`), `gammaD` at the actual D; `Ref.ref_bound`
  and `Comp.row_certified` take `nle m 64` and `nle D 69`.
- **Norms:** `Norm.antt` at length ≤ 2,048 — `sqsum ≤ 2^51`, `acc ≤ 2^53`,
  `root ≤ 2^27`, `normVal ≤ 2^31`, `norm_dominates` re-proved; `radius_dominates`
  hypotheses at 2^31.

Also done: **upper rounding** — `upper_ge` in `proof/math/src/Upp.antt` proves the stored
upper `fl64(center + radius) + (|center| + |radius|)·2^-49 + 2^-1070` (the code in
`head.ts`, `certhead.cpp`, `certhead-screen.cpp`) is at least `center + radius`, so a row
whose exact score exceeds the seed score is never dropped by the `upper >= score` filter.

Still open for the model links (unchanged, see below): packed metadata validation,
floating-point comparisons into `certified_pick`, and the kernel refinement. LFM3 measurements (not proofs): 384 positions, 0 decision errors / 0 bound
violations (`docs/certified-greedy-report.md`, LFM3 section).

### Roadmap step 6: native GGUF screening (open)

The [roadmap](proposal-04-certhead.md#roadmap-and-benchmarks) requires a separate proof for
the Q6_K head in Liquid AI’s LFM3-1.7B Q4_K_M GGUF. The file has no separate `output.weight`;
[llama.cpp uses the tied embedding](https://github.com/ggml-org/llama.cpp/blob/master/src/models/lfm3.cpp).
The BF16 FMA model and symmetric INT6 limits above do not establish Q6_K parity.

- Pin the GGUF and llama.cpp CPU build. Validate the tied tensor, block decoding and scales.
- Bound the actual scorer, including activation conversion, accumulation and reduction order.
  Show that rescoring, ties and fallback reproduce the stock greedy decision.
- Audit every row on saved vectors, then compare token sequences and throughput on the same
  file with screening off and on. Report these results separately from BF16.

Measured so far (not proved): `tools/gguf_q6k.py` reads the tied `token_embd.weight` (Q6_K,
128,000 × 2,048, 8 blocks of 256 per row, 210 B/block, 215.0 MB) from the official GGUF and
dequantizes it with `dequantize_row_q6_K`; `tools/gguf_screen.py` screens the Q6_K head
against a NumPy emulation of the pinned llama.cpp Q6_K×Q8_K functions (native cross-check
8/8 argmax). The certificate must be computed on the Q8_K-reconstructed input x̂ = d·[b]·qs,
not on x: `tools/gguf_red_test.py` keeps a crafted valid x where an x-based radius leaves the
dense ID outside its interval and the screen picks wrong. With the x̂-based certificate: 384
saved vectors, 0 violations, 0 mismatches (simulated shortlist). The pinned llama.cpp
checkout (`e922afc6`) is patched (`tools/llama_patch/`, `CERTHEAD_SCREEN=1`) to screen the
tied Q6_K head inside the LFM3 output head and rescore survivors with its own
`ggml_vec_dot_q6_K_q8_K`: 16 prompts × 24 steps → 384/384 tokens identical to stock
llama.cpp, 96 audited positions with 0 bound violations, worst use 12.0%, 0 fallbacks.
The kernel bounds (Q8_K activation quantization, Q6_K dequantization, block scales, native
accumulation) and the running-kernel refinement remain open.

## Machine-checked so far (AnTT, standalone project `proof/math/`)

Run: `antt check src` from a copy of `proof/math/` at `rattle/examples/certhead-math/`
(mounts in `antt-project.json` point at the rattle checkout). Lib 18, Tree 122,
Norm 62, Ref 47, Comp 40, Kern 3, Upp 5 — 297 declarations admitted, 0 rejected, 0 holes.

| theorem | file | statement |
|---|---|---|
| Lagrange identity | `proof/math/src/Lib.antt` | `sqsum xs * sqsum ys ≡ dot xs ys * dot xs ys + lagrange xs ys` |
| Cauchy–Schwarz (squared) | `proof/math/src/Lib.antt` | `dot xs ys * dot xs ys ≤ sqsum xs * sqsum ys` for `length xs ≡ length ys` — bounds the residual terms |
| binary32 tree error | `proof/math/src/Tree.antt` | `tree_error`: `|eval t − exact t| ≤ bound t`, where a leaf rounds its product, a node rounds its sum, and a `plain` leaf is an exact (unrounded) value (for FMA chains) (uses `RattleFloats.Proofs.Rounding.fl_error`: `|fl x − x| ≤ 2^-24·|x| + 2^-150`) |
| closed-form tree bound | `proof/math/src/Tree.antt` | `bound_le_closed`: `bound t ≤ ((1+u)^depth t − 1)·mag t + (2^depth t − 1)·(1+u)^depth t·e0` with `u = 2^-24`, `e0 = 2^-150` |
| Bernoulli bound for γ | `proof/math/src/Tree.antt` | `Q_bernoulli`/`Q_gamma_mul`: `(1+u)^k·(1 − k·u) ≤ 1` and `((1+u)^k − 1)·(1 − k·u) ≤ k·u` for `k·u < 1` |
| contract γ form | `proof/math/src/Tree.antt` | `gamma_cor`: `(1+u)^k − 1 ≤ (k·u)·inv(1 − k·u)` for `k·u < 1` (via `div_le` + `Order.mul_cancel`) |
| closed form ≤ γ·mag + e0-term | `proof/math/src/Tree.antt` | `closed_le_gamma`: `closed t ≤ (D·u)·inv(1 − D·u)·mag t + (P D − 1)·Q D·e0` for `depth t ≤ D` |
| numeric facts at D = 37 | `proof/math/src/Tree.antt` | `d37_lt`, `d37_half`, `Q37_le_two`, `tiny_num`: `2^38·2^-150 ≤ 10^-19` (machine-checked by the reals solver) |
| **one-row reference error** | `proof/math/src/Tree.antt` | `row_boundD69`: `close (γ_D·mag t + 2^-80) (eval t) (exact t)` with `γ_D = D·u·inv(1−D·u)` for any reduction tree of `depth t ≤ D ≤ 69` (v1 `row_boundD` / `row_bound37_112` keep the 2^-112 tail for `D ≤ 37`) (the contract's γ at `D = m+5`; `row_bound37_112` is the `D = 37` special case) |
| fp64 accumulator, one step | `proof/math/src/Norm.antt` | `step_close`: `\|accStep acc a − (acc + a²)\| ≤ u64(2+u64)(acc + a²) + (2+u64)·e0₆₄` |
| fp64 accumulator, whole fold | `proof/math/src/Norm.antt` | `fold_close`: `\|normAcc acc xs − (acc + sqsum xs)\| ≤ 4k·u64·T + 4k·e0₆₄·(1+u64)^k` for `k = length xs`, `k·u64 ≤ 1/8`, `acc + sqsum xs ≤ T` |
| accumulator bounds | `proof/math/src/Norm.antt` | `acc_crude`/`acc_low`: `normAcc 0 xs` within `3·sqsum + 2·C64` and above `sqsum·(1 − 2^-38) − 2^-1000` (for the domain `VecOk`, `d ≤ 2048`) |
| root bound | `proof/math/src/Norm.antt` | `root_sq_ge`: `x − 2^-2240 ≤ root x·root x` for `0 ≤ x ≤ 2^53` |
| rounded sqrt | `proof/math/src/Norm.antt` | `sqrt_dom`: `x·(1 − 2^-52) − 2^-1040 ≤ (fl64(root_to_round x))²` for `2^-299 ≤ x ≤ 2^53` |
| **stored norm dominates** | `proof/math/src/Norm.antt` | `norm_dominates`: `sqsum xs ≤ normVal xs·normVal xs` for any `VecOk` list of length ≤ 2048 — the fp64 squares → sequential sum → correctly rounded sqrt → ×slack chain, all rounding included |
| **the composition** | `proof/math/src/Comp.antt` | `row_bound`: given the reference tree error, the five norm bounds, the centre rounding (`\|center − dot wq xq\| ≤ 1e-12·\|center\|`) and the radius bound (`bracket·(1+2^-35) + 2^-112 ≤ R`), then `\|eval t − center\| ≤ R` — the full triangle chain with `abs_dot_le` (Cauchy–Schwarz) for both quantization residuals |
| **centre rounding** | `proof/math/src/Comp.antt` | `centre_close`: for `center = fl64(proxyDot · fl64(sx · sw))` with `\|proxyDot\|` an integer or 0 and both scales fp32-magnitude or 0, `\|center − sw·sx·proxyDot\| ≤ 1e-12·\|center\|` |
| **fp64 radius chain** | `proof/math/src/Comp.antt` | `radius_dominates`: the 9-step fp64 chain (`rad0`…`radR`, mirroring `src/certhead/head.ts`) satisfies `bracket·(1 + 2^-35) + 2^-80 ≤ R` |
| **reference reduction modelled** | `proof/math/src/Ref.antt` | `refTree` = the contract §2 reduction (32 lanes × FMA chains over blocks, `(a+b)+(c+e)`, then 8→4→2→1); `refTree_exact = dot w x`, `refTree_mag = Σ\|w_i x_i\|`, `refTree_depth = d/32 + 5`; `ref_bound`: the FMA reference score satisfies `close (γ_D·Σ\|w_i x_i\| + 2^-80) z (dot w x)` at `D = m+5 ≤ 69` (`nle m 64`) |
| **Q6_K dequantization rounding** | `proof/math/src/Kern.antt` | `deq_round`: for the two binary32 roundings of `dequantize_row_q6_K`, `|fl32(fl32(d_w·sc)·q) − d_w·sc·q| ≤ 3·u·|d_w·sc·q| + 40·e0` for `|q| ≤ 32` (u = 2^-24, e0 = 2^-150); `scale_round`: the block scale `d = fl32(d_w·d_act)` times an exact integer block sum `aux` satisfies `|fl32(d_w·d_act)·aux − d_w·d_act·aux| ≤ u·|d_w·d_act·aux| + e0·|aux|` |
| **upper rounded up** | `proof/math/src/Upp.antt` | `upper_ge`: for `R ≥ 0`, `|c| ≤ 2^60`, `R ≤ 2^60`, `c + R ≤ fl64(fl64(c + R) + (|c| + |R|)·2^-50 + 2^-1071)`; the code adds `(|c| + |R|)·2^-49 + 2^-1070`, which dominates that margin |
| **certified row bound** | `proof/math/src/Comp.antt` | `row_certified` (conditional on the open model links below): for a row/vector in the contract domain, a runtime γ `gammaR` with `0 ≤ gammaR ≤ 1` and `γ_D ≤ gammaR·(1+2^-50)`, `\|eval (refTree w x m) − center\| ≤ radR gammaR ‖w‖ ‖w−ŵ‖ ‖x‖ ‖ŵ‖ ‖x−x̂‖ center`; `gamma_rounds` and `c12_close` are standalone lemmas (only `gamma_rounds` has premises; neither is a transfer through the rounded chain) |

`antt check src`: Lib 18, Tree 122, Norm 62, Ref 47, Comp 40, Kern 3, Upp 5 — 297 declarations admitted, 0 rejected, 0 holes.

### Open model links (what `row_certified` is conditional on)

The AnTT statements are proved; the following links between the model and the running code
are not machine-checked yet (raised in review of commit `5930668`, all still open):

1. **γ at the contract's D** — `row_boundD`/`ref_bound` now use `gammaD D` with `D = m+5`
   (not γ₃₇). The runtime γ is the fp64 value `fl64(γ_D)`; `gamma_rounds` is a standalone
   conditional lemma (`D·u < 1`, `2^-24 ≤ γ_D`) giving `γ_D ≤ fl64(γ_D)·(1 + 2^-50)`;
   `row_certified` assumes `0 ≤ gammaR ≤ 1` and that relation — it does not discharge them.
2. **Rounded fp64 literals vs the exact-rational model** — the transfer is **open** for both
   literals. `Norm.normVal` multiplies by the exact rational slack `1 + 1/10^10` while the JS
   double `1.0000000001` is slightly above it (transfer needs `fl64(1+1/10^10) ≥ 1+1/10^10`,
   checked numerically, not proved in AnTT). The bracket in `Comp.antt` multiplies by the
   exact `1/10^12` while the JS double is below it; `c12_close` only proves the absolute
   bound `fl64(1e-12) ≥ 1/10^12 − 2^-91` (≈ 4e-16 relative) and is not used by `row_bound` /
   `row_certified` — a transfer through the rounded chain is not proved.
   `radius_dominates` uses the rounded `slackC = fl64(1+1/10^10)` and `tinyC = fl64(1e-19)`.
3. **TS double-rounded reference** — the TS scorer (`Math.fround(acc + w*x)`) is
   double-rounded and can differ from the FMA reference (`dense_dot`) by one binary32 ulp at
   a midpoint, flipping ties. `refTree` models the **FMA** reduction; the TS reduction needs
   its own proof, but the same `γ_D` suffices: with `u = 2^-24`, `v = 2^-53`,
   `a = (1+u)(1+v)`, `a(1−u) = (1−u²)(1+v) ≤ 1`, so `a^D(1−D·u) ≤ 1` and `a^D − 1 ≤ γ_D` even
   with both roundings at every node (tiny tail absorbed separately).
4. **Domain of W** — `VecOk B2` requires `|w_i| ≤ 2^20` and `w_i = 0` or `|w_i| ≥ 2^-149`
   (the model's condition on originals, reconstructions and residuals — not the runtime
   rejection rule, which is `quantizeInto`'s `2^-40` floor for both `W` and `x`). FP16/INT8
   reconstructions satisfy it; a BF16 weight with INT4 codes (limit 7) at peak `2^20`
   reconstructs `1048576.046875 > 2^20` and is outside the proved domain (`docs/contract.md` §1).
5. **Float bridge to the pick** — `proof/certhead/src/lib.rt` consumes `i64` scores and
   upper bounds; the running code compares fp64 values. A comparison-preserving float→int
   bridge, monotonicity of `upper = center + radius` and FP32-score representability in FP64
   are still to be stated and proved.
   Also: `fromPacked` trusts the stored norms/codes, and `tools/extract.py` computes the
   artifact norms with `einsum` (not the modelled sequential fp64 fold), so the shipped
   artifact norms are not the modelled computation.
6. **Kernel refinement (proof checklist item 8)** — the running quantization / norm / centre / radius /
   upper-bound code paths are not yet connected to the modelled quantities.

## Rattle crate `proof/certhead/` — **proven** with the bootstrapped compiler

The Rattle compiler was bootstrapped from source (stages 0–5, stages 4/5
byte-identical, `build/rattle`). All goals are answered; the full build and the
tests pass:

```
bazel build //examples/certhead:certhead            # exit 0: library proven
bazel build //examples/certhead/app:certhead_app    # exit 0: verdict + verified binary
bazel test  //examples/certhead:certhead_test       # PASSED (3 fixture tests)
./bazel-bin/examples/certhead/app/certhead_app      # exit 0
```

| function | proven contract |
|---|---|
| `proxy_dot` | exact INT8×INT16→INT32 accumulation: no i32 overflow for `d ≤ 1024` with codes clamped to ±127/±16383 (max partial sum 2,130,576,384 < 2^31), `result ≡ dot_sum` in ℤ; `loop-index-preserved` + `returns` |
| `proxy_dot6` | contract v2 (LFM3-1.7B): exact INT6×INT16→INT32 accumulation for `d ≤ 2048` on decoded i8 codes clamped to ±31/±16383 (max partial sum 1,040,123,904 < 2^31), `result ≡ dot_sum` in ℤ; same invariant shape with `AbsLe (index * 31 * 16383)`; `loop-index-preserved` + `returns`. The packed 6-bit decoding itself is not proved here (TS `packInt6`/`unpackInt6` is tested) |
| `int6_decode` | packed INT6 decode: for bits `0..63`, the 6-bit two's-complement value is in `[-32, 31]` (`specs.Int6Code`); a validated proxy block excludes the `-32` pattern so the `±31` requires of `proxy_dot6` hold |
| `metadata_ok` | contract v2 head metadata: `v > 0`, `0 < d ≤ 2048`, `d % 32 == 0`, `v·d ≤ 2^31 − 1`, `d·31·16383 < 2^31` (`specs.MetaOk`); the LFM3-1.7B 128000×2048 head passes, out-of-contract shapes are rejected (tests) |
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
given scores and upper bounds). The one-row **bound** arithmetic is the AnTT
math in `proof/math/`: the reference tree error at `γ_D` (`row_boundD`), the
fp64 norm domination (`norm_dominates`), the centre rounding (`centre_close`),
the fp64 radius chain (`radius_dominates`), the composition (`row_bound`) and
the FMA reference model (`refTree`, `ref_bound`), assembled in `row_certified`.
`row_certified` is conditional on the open model links listed above (the
rounded-literal transfer, the TS double-rounded scorer, the W domain and the
float bridge to the pick) — it is **not** a proof about the running code yet.

- **Proof checklist** (steps 3–4 of the proposal):
  1. ~~`(Q d − 1) ≤ γ_d`~~ — done (`gamma_cor`);
  2. ~~`(P d − 1)·Q d·e0 ≤ tiny = 1e-19` for depth ≤ 37~~ — done (`closed37`, `row_bound37`);
  3. ~~fp64 accumulator error of the norm fold~~ — done (`fold_close` in `Norm.antt`);
  4. ~~fp64 norm computation dominates the true norms~~ — done (`norm_dominates`: accumulator bounds `acc_low`/`acc_crude`, root bound `root_sq_ge`, rounded sqrt `sqrt_dom`, slack multiply);
  5. ~~radius arithmetic in fp64 and centre rounding~~ — done (`radius_dominates`, `centre_close`);
  6. ~~composition: `|eval t − centre| ≤ radius`~~ — done (`row_bound`);
  7. ~~the modelling link `eval t` / `dot w x` / `mag t` for the reference FP32
     reduction~~ — done for the FMA reference (`Ref.antt`: `refTree`, `refTree_exact`, `refTree_mag`,
     `refTree_depth`, `ref_bound`; assembled in `row_certified` at `D = m+5`);
  8. the Rattle kernel refinement: show the running code computes these values
     (the quantization, norm, centre, radius and upper-bound code paths, and the
     correspondence with the modelled quantities) — **open**; see "Open model links".

Notes (found while wiring the composition):
- the JS literal `1e-19` is a binary64 slightly **below** 1/10^19; the sharp tree e0
  term is `2^-80` (`e0_tail_69`, `row_boundD69`), so `TINY = fl64(1e-19) ≥ 2^-80` holds with
  room to spare — the composition uses the `2^-80` form (v1 2^-112 for `D ≤ 37` is a special case).
- the JS literal `1.0000000001` is the double `1 + 1.0000000827e-10`; with the fp64
  roundings on the radius chain the guaranteed factor is `1 + 2^-35` (still ≥ 1), so
  `row_bound` and `radius_dominates` use `(1 + 2^-35)`.
- the runtime γ is `fl64(γ_D)`; `gamma_rounds` proves `γ_D ≤ fl64(γ_D)·(1 + 2^-50)`,
  which `row_certified` takes as its `gammaR` relation.

## Reproduce on a fresh machine (no Rattle bootstrap)

```sh
proof/reproduce.sh            # workdir: ./proof-work
```

Needs x86-64 Linux (or WSL2), git, curl, Bazelisk (as `bazel`), ~10 GB disk and network.
The script:

1. clones the public Rattle repo at the pinned commit `3237c1496bb7566637d2bacf51c67d8c984d4e56`
   (https://github.com/anthropics/rattle);
2. downloads the prebuilt proof-check binaries from this repo's `proof-binaries` release
   (https://github.com/Ungter/fireworks/releases/tag/proof-binaries, built from the same
   commit, checksums verified): `antt` (the AnTT checker, 61 MB) and `rattle` (the
   bootstrapped compiler, `build/rattle`, 112 MB) — so the 4–6 h bootstrap is skipped;
3. copies `proof/math/` into `examples/certhead-math/` and runs `antt check src`
   (297 declarations admitted, 0 rejected, 0 holes — a cold check takes seconds);
4. copies `proof/certhead/` into `examples/certhead/` and runs
   `bazel build //examples/certhead:certhead` and `bazel test //examples/certhead:certhead_test`.

Trust note: `antt` and `rattle` are trusted binaries — the same trust the Rattle bootstrap
itself has (its final compiler is not verified). To rebuild the compiler from source, run
Rattle's `bootstrap.sh` (4–6 h), or `bootstrap.sh <given compiler>` with the release binary
(much faster, but then that compiler is trusted). The proofs are rechecked by `antt` / the
compiler; nothing else is assumed.

## How to resume (development checkout)

```sh
# math check:
cp proof/math/src/*.antt ~/rattle/rattle/examples/certhead-math/src/
wsl -d Ubuntu-24.04 -- bash -lc "cd ~/rattle/rattle/examples/certhead-math && ~/rattle/rattle/build/cargo/release/antt check src"
# crate dev loop / full build:
cp -r proof/certhead/* ~/rattle/rattle/examples/certhead/
wsl -d Ubuntu-24.04 -- bash -lc "cd ~/rattle/rattle && PATH=\$HOME/bin:\$PATH bazel run //examples/certhead:certhead.dev -- --only certified_pick"
wsl -d Ubuntu-24.04 -- bash -lc "cd ~/rattle/rattle && PATH=\$HOME/bin:\$PATH bazel build //examples/certhead:certhead"
```
