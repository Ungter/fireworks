# CertHead · frozen contract (v1)

Proposal step 2. Everything the TypeScript port (`src/certhead/`) implements and the tests
check. The C++ harness in `experiments/certhead.cpp` is the oracle, not trusted proof code.

## 1. Inputs

| | |
|---|---|
| Hidden vector `x` | binary32 values, length `d`. Domain: every `|x_i| ≤ 2^20` and (`x_i = 0` or `|x_i| ≥ 2^-40`). NaN / ±Inf rejected. |
| Head rows `W` | `v × d`, packed FP16 or BF16 bits. Packing exactness is checked, never rounded. The proved model (`VecOk`) requires every decoded weight `|w_i| ≤ 2^20` and (`w_i = 0` or `|w_i| ≥ 2^-149`); that is a condition on the originals, reconstructions and residuals of the model, not a runtime rejection rule (the runtime input floor is `quantizeInto`'s `|·| ≥ 2^-40`, for both `W` and `x`). FP16 and INT8 reconstructions satisfy it; a BF16 weight with INT4 codes (limit 7) at peak `2^20` reconstructs `1048576.046875 > 2^20` and is outside the proved domain. |
| Shape | `d % 32 == 0`, `d ≤ 1024`, `v ≥ 1`. |

Out-of-domain input raises `DomainError`; the screened path must not be used (the demo falls
back to the dense scorer and flags the step).

## 2. Reference scorer `z_i` — the contract FP32 reduction

Port of `dense_dot` in `experiments/certhead.cpp`:

- four independent 8-lane FMA streams over 32-element blocks — lane-wise fused multiply-add,
  single FP32 rounding per element operation;
- FP32 pairwise sums `(a+b)+(c+e)`, then the 128-bit fold, then the 4→2→1 shuffle fold;
- weights decoded exactly from FP16/BF16; `x` read straight from binary32.

In TypeScript each lane step is `Math.fround(acc + w*x)`: the product of two binary32 values
is exact in binary64, the sum rounds to binary64, the narrowing rounds to binary32. This is a
**double-rounded** step, not a single-rounded FMA: when the binary64 sum lands on a binary32
midpoint the result can differ from `fmaf` by one binary32 ulp, and that can flip a tie in the
final score. The TS port and the C++ FMA oracle (`dense_dot`) are therefore not bit-identical;
the machine-checked row bound (`docs/rattle-proof-status.md`) models the FMA reduction. The TS
double-rounded reduction needs its own proof, but the same `γ_D` suffices for it: with
`u = 2^-24`, `v = 2^-53`, `a = (1+u)(1+v)`, one has `a(1−u) = (1−u²)(1+v) ≤ 1` (since `v < u²`),
so `a^D·(1−D·u) ≤ 1` by Bernoulli and `a^D − 1 ≤ γ_D` even with both roundings at every node
(the tiny tail is absorbed separately). That bounds the error against the exact dot; it does
not make the TS scorer bit-identical to the FMA one.

**Winner:** the lowest token ID among maximum `z_i` (strict `>` scan from index 0).

## 3. Proxy and norms

Per row: `scale_w = f32(peak_w / 127)` (`1` if `peak = 0`), codes
`q_w = clamp(rne(w / scale_w), −127, 127)` where `rne` is round-half-to-even. Norms in fp64:
`‖w‖`, `‖ŵ‖`, `‖w−ŵ‖`, each multiplied by `slack = 1.0000000001`.

Per vector: the same with limit `16383` → int16 codes `q_x`, `scale_x`, norms.

A binary32 scale times any supported code is exact in binary64, so every residual is computed
without rounding error.

## 4. Center, radius, upper bound

```
proxyDot = Σ q_w[i] · q_x[i]                    exact (|sum| < 2^31, fp64 exact to 2^53)
center   = proxyDot · (scale_x · scale_w)        fp64
γ        = gu / (1 − gu),  gu = (d/32 + 5)·2⁻²⁴
radius   = [ (γ·‖w‖ + ‖w−ŵ‖)·‖x‖
           + ‖ŵ‖·‖x−x̂‖
           + |center|·1e-12 ] · slack + 1e-19
upper    = center + radius
```

**Contract obligation:** `center − radius ≤ z_i ≤ upper` for every row. `γ·‖w‖·‖x‖` covers the
FP32 rounding of the reference tree; `‖w−ŵ‖·‖x‖ + ‖ŵ‖·‖x−x̂‖` covers both quantization
residuals by Cauchy–Schwarz; the last terms absorb fp64 rounding of `center` and subnormals.

## 5. Decision

1. `seed = argmax center` (lowest ID on ties); `score = z_seed` (one reference dot product).
2. Keep `i ≠ seed` iff `upper_i ≥ score` — **ties are kept**.
3. If `kept + 1 > floor(v / 8)` → return `dense(x)` (full reference pass).
4. Otherwise `best = seed`; for each kept `i` in ascending order: if `z_i > score` or
   (`z_i == score` and `i < best`) → `best = i, score = z_i`. Return `best`.

## 6. Correctness statement

Given the obligation in §4: `screen(x) = dense(x)` for every supported `x`.

- a discarded row has `z_i ≤ upper_i < score = z_seed` — it cannot be the winner;
- every surviving row and the seed are scored exactly, and the tie rule is identical to the
  dense rule (lowest ID among equal maxima);
- the fallback path is the dense scorer itself.

Weakened variants (sabotage knobs in `Sabotage`): `shrinkRadius < 1` breaks §4; `dropTies`
drops the `=` in step 2, which can discard an exact tie; `skipSeedRescore` uses the proxy
center as `score`; `incumbentTies` drops the `i < best` tie rule in step 4.

## 7. Verification status

| what | where | result |
|---|---|---|
| ported `test_head` fixtures (both packings, bits 4/8, 64 random + ones/zeros, misleading-32, width-1024 extremes, domain rejects) | `test/core.test.ts` | pass |
| adversarial suite (aligned residuals, domain edges, rne ties, extreme codes, duplicate-row ties, fallback boundary, hill-climb bound-ratio search) | `test/adversarial.test.ts` | pass, 0 violations |
| real-data replay, pythia-14m, 384 positions | `test/model.test.ts` + Replay tab | 0/384 screen ≠ dense, 5 seed errors rescued, mean 1.27 rows rescored — matches the C++ harness |
| real-data replay, SmolLM2-135M, 384 positions | Replay tab (artifact) | see demo |
| machine-checked row-bound arithmetic (tree error at γ(m+5), fp64 norms, centre rounding, fp64 radius chain, FMA reference reduction model, composition `|eval t − center| ≤ R`) | `proof/math/` (AnTT) | **proved** for the FMA reference (`dense_dot`), conditional on the fp64 rounding of the model literals and on the runtime γ rounding (`docs/rattle-proof-status.md` lists the open model links) |
| machine-checked selection layer (integer accumulation, certified pick, fallback) | `proof/certhead/` (Rattle) | **proved** |
| **machine-checked proof that the running kernel computes valid bounds** | Rattle refinement backend | **proposed, not yet done** — the arithmetic and the reference-reduction model are proved; the remaining step is the link from the running quantization/norm/radius code to that model |

## 8. What is outside the claim

The transformer body, GPU execution, sampling, training and parity with arbitrary inference
engines. The certificate covers the head step given a supported hidden vector; changing body
weights changes the input (see the 4-bit body experiment in the report).

## 9. Extension v2 — LFM3-1.7B: width 2,048, INT6 proxy, 64-block reduction

The LFM3-1.7B target (`docs/proposal-04-certhead.md`) keeps every rule of v1 and changes
three numbers: the width limit, the proxy bit width and the block count.

| | v1 | v2 (LFM3-1.7B) |
|---|---|---|
| width `d` | `d ≤ 1024` (32 blocks) | `d ≤ 2048` (64 blocks), `d % 32 == 0` |
| proxy codes | INT8 (±127) or INT4 (±7) | **INT6 (±31)**, still INT8/INT4 where they fit |
| activation codes | INT16 (±16,383) | same |
| reduction depth `D = d/32 + 5` | `D ≤ 37` | `D ≤ 69` |

- **Shape and domain.** `d % 32 == 0`, `d ≤ 2048`, `v ≥ 1`, `v·d ≤ 2^31 − 1`. Input domain
  unchanged: `|x_i| ≤ 2^20` and (`x_i = 0` or `|x_i| ≥ 2^-40`); the packed head is BF16 (tied
  embeddings) or FP16, decoded exactly.
- **INT6 proxy packing.** Per row: `scale_w = f32(peak_w / 31)` (1 if `peak_w = 0`), codes
  `q_w = clamp(rne(w / scale_w), −31, 31)`. Codes are packed four per three bytes, 6-bit
  two's complement, little-endian bit order (`packInt6` / `unpackInt6` in
  `src/certhead/quantize.ts`); `v·d·3/4` bytes for the proxy (`196.6 MB` for 128,000 × 2,048).
  Norms `‖w‖`, `‖ŵ‖`, `‖w−ŵ‖` in fp64, each `× SLACK = 1.0000000001`.
- **Integer dot.** `|Σ q_w[i]·q_x[i]| ≤ d·limit·16383` must stay below `2^31`:
  INT6 at `d = 2048` gives `1,040,123,904` (fits); INT8 at `d = 2048` would give
  `4,261,152,768` (overflow) and is rejected (`DomainError` in TS, `null` from
  `create_head` in C++). INT8 therefore remains limited to `d ≤ 1024`.
- **Reference scorer.** The v1 FP32 reduction unchanged, over `d/32` blocks of 32:
  four 8-lane FMA streams, `(a+b)+(c+e)`, then the 8→4→2→1 fold. Depth `D = d/32 + 5 ≤ 69`.
- **Centre, radius, upper bound.** Same formulas with `γ = gu/(1 − gu)`,
  `gu = D·2^-24` at the actual `D` (not a fixed 37); `SLACK` and `TINY = 1e-19` unchanged.
  The stored upper rounds up: `upper = fl64(center + radius) + (|center| + |radius|)·2^-49 +
  2^-1070`, proved to be ≥ `center + radius` (`upper_ge` in `proof/math/src/Upp.antt`).
- **Decision rule.** Unchanged: seed = argmax centre (lowest ID on ties); rescore the seed;
  keep `i ≠ seed` with `upper_i ≥ score` (ties kept); fallback to the dense pass when more
  than `v/8` survive; lowest-ID argmax of the rescored rows.
- **Proof status for v2.** The AnTT row bound is proved at `γ_D` for any `D ≤ 69`
  (`gammaD`, `closed_le_D69`, `row_boundD69`, tail `2^-80`), the norm domination for lists
  up to 2,048 entries (`norm_dominates`, `VecOk`), and the selection layer for integer dots
  up to `1,040,123,904`. Rattle `proxy_dot6` proves the INT6×INT16 accumulation on decoded
  i8 codes for `d ≤ 2048` (weight limit 31); the packed 6-bit decoding is tested in TS
  (`packInt6`/`unpackInt6`), not proved. The open model links of §7 apply unchanged.
