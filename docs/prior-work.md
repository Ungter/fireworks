# Prior work behind CertHead

Sources read on 18 December 2026 for [proposal 04](proposal-04-certhead.md). Every bullet below
states only what the cited page says. Where a claim comes from a project's own summary rather
than from code or proofs I read directly, the bullet says so.

## 1. SamMausberg/verified-progress

<https://github.com/SamMausberg/verified-progress> (scraped 18 Dec 2026; README only, not `paper/paper.pdf`)

- Preprint, October 2026, "The Work a Verifier Needs: Certified Int8 Output Heads That Match a
  Production Kernel's Rounding". One author, explicitly *not* peer reviewed. Also a repository of
  exact-arithmetic references, Lean files, and serving measurements on Qwen3.5-4B under SGLang on
  one NVIDIA GH200.
- Its method is the same shape CertHead proposes: "an int8 copy of the head bounds every entry's
  score, the few entries that could still win are recomputed exactly, and any position the bounds
  cannot decide runs the stock head."
- The contract is stated against the *stock engine's* token, not an ideal FP32 sum: the kernel sums
  each logit in FP32 in an order it chooses, rounds to BF16, and returns the first index among
  equal maxima. The paper says the exact-arithmetic winner differs from the engine's token at about
  0.5% of greedy positions, so "exact" is defined relative to the closed-source kernel.
- The proof needs a bound on that kernel's rounding error, which "no vendor documents", so the paper
  names two *error models* — conservative and Hopper — and tests them; "neither is established for
  all inputs." Undecided positions fall back to the stock head, so "a failed certificate costs time,
  not agreement."
- What is machine-checked (Appendix A.10): Lean 4.19.0 elaborates three files with no `sorry`,
  `admit` or added axiom, over integers standing for scores after clearing a common denominator:
  `formal/CertifiedArgmax.lean` (decision logic, candidate filter, races, acceptance guards),
  `formal/DecisionGuards.lean` (scaled-integer guards, deterministic replay, stale-state guards),
  `formal/StockDecision.lean` (Lemma 2.2, Theorem 2.3, screen margin, Proposition 2.4 under a
  stated rounding model). Explicitly *outside* the checker: IEEE rounding itself (argued on paper),
  the kernel's error bound, exponentials and probability (`formal/STATUS.md`).
- Measured result: on 60,000 captured decode positions replayed through the GPU kernel, it
  recomputes about 1.8 entries per decision and leaves 0.28% of positions to the stock head under
  the Hopper model, 1.46% under the conservative one; with that fallback every token equals the
  engine's. In check mode inside SGLang, none of 196,734 checked positions differed.
- Served cost is small because the head is a small target: the head takes 10.3% of a plain decode
  step at batch 1 and 6% at batch 128, so "even a free head would speed the batch-1 step up by only
  about 11%". Served throughput gains were 1.3–4.6% at concurrency 1 and the head *lost* 1.0–3.0%
  at c = 2–8 where verify/draft calls fall back.
- The README states plainly that "certified greedy screening of an LM head is prior art"; what the
  paper claims to add is the contract with a closed-source kernel's rounding, plus "transport"
  (which the paper reports as failing: it lets a verifier skip at most ~0.6% of the vocabulary).
- Reference implementation lives in `src/precision_reference.py` (emulates BF16/FP32/FP64 rounding
  on rationals) with 21 test methods / 40,015 checks in `tests/test_precision.py`.

## 2. tjm8874/LeanSonic — PR #327

<https://github.com/tjm8874/LeanSonic/pull/327> (merged 29 Nov 2026, +5191 / −144)
Repo: <https://github.com/tjm8874/LeanSonic>

- LeanSonic is described by its README as a "Lean 4-verified, zero-dependency Rust and CUDA
  inference engine for NVIDIA Blackwell GPUs (`sm_120a`/`sm_121a`)", aiming at bit-exact (`0-ULP`)
  parity with solo decode, driven by an autonomous Issue→PR→5-gates→merge loop. The README claims
  5,474 Lean 4 theorems across 68 modules, `0 sorry`, `0` custom axioms.
- PR #327 implements a "clean-room, Lean 4-verified 0-ULP Certified Proxy Greedy LM Head": an
  NVFP4 `mxf4nvf4.m16n8k64` Tensor Core proxy, an IEEE-754 outward-rounded Cauchy–Schwarz residual
  envelope, exact lowest-ID lexicographic tie-breaking, and a full-vocabulary Stage 4 fallback when
  `suspect_count > CERT_HEAD_MAX_SUSPECT_ROWS` (16,384). Targets Inkling-2-Mini (`V = 200,058 ×
  2,304`, softcap 30.0) and Qwen3.8-Flash-Next (`V = 248,320 × 2,560`).
- Gate 1 (the proof gate) is `spec/LeanSonic/Proofs/CertifiedHead.lean`, built and checked by
  `ci/check_lean_axioms.py` for `0 sorry`, `0` custom axiom, `0 Lean.ofReduceBool`. The seven
  theorems listed are: `cauchy_schwarz_list_int`; `certified_sqrt_upper_via_mul_rd` (outward-rounded
  sqrt via `mul.rn.f32`/`mul.rd.f32`); `certified_upper_bound_sound` (outward-rounded proxy dot +
  residual norm product + quantization envelope upper-bounds the exact logit `d_v <= U_v`);
  `pruned_row_cannot_win_lex_argmax` and `certified_lex_argmax_eq_full_exact` (lexicographic
  `(logit_rank, -token_id)` pruning preserves the exact lowest-ID winner under arbitrary
  floating-point ties); `softcap_approx_cutoff_sound`; `stage4_graph_safe_fallback_exact`
  (equivalence of the fallback path); plus two resource/roofline theorems
  (`certified_head_kernels_strict_valid`, `certified_head_proxy_gddr7_bound`).
- The Lean-verified *values* emitted into generated Rust/CUDA are constants: `CERT_HEAD_TILE_M`,
  `CERT_HEAD_TILE_K`, `CERT_HEAD_SEED_ROWS`, `CERT_HEAD_MAX_SUSPECT_ROWS`.
- What carries the proof to the *kernels* is not a proof: Gate 2 is `ci/audit_sass.py`, a static and
  `--cubin` SASS audit across 5 cubins (`STACK: 0`, `0 CALL.REL.NOINC`, `0` narrow `LDG.E.[U/S]8`,
  `pdl_wait()` verified) with a per-kernel register/SMEM table; Gate 3 is a numerical regression
  test plus `compute-sanitizer --tool memcheck --padding 65536` (`0 errors`) with six planted-fault
  red-controls (`LEANSONIC_CERT_HEAD_FAULT=1..6`, each caught, `rc = 77`). The theorems are stated
  over ideal outward-rounded operations; that the PTX emits those operations is audited, not proved.
- Gate 4 numbers are reported by the PR author from `ABBA × 5` runs on Blackwell cards: standalone
  head 1.67× at M=1 for Inkling-2 Q8_64 and up to 7.34× at M=16 for Qwen3.8 Q8_32, all claimed
  100% 0-ULP; real-model E2E gains +3.40%, +1.70%, +3.26% and +0.49% over 192 greedy tokens with
  `0-ULP = PASS`. Canaries pass with `nonfinite_logits: 0`.
- Also present: a VRAM protection policy (`LEANSONIC_CERT_HEAD=auto|1|0`) that skips proxy
  allocation when expert layers spill or free VRAM is short, and attribution to
  `Alexintosh/Frankengine` (Apache-2.0) for the mathematical `CERT_HEAD` concept.
- Not accessible: several GitHub page fragments on the PR rendered as "There was an error while
  loading" (reviewer/label widgets); the PR conversation contained only the author's summary, no
  reviewer discussion, and I did not read `CertifiedHead.lean` itself.

## 3. anthropics/rattle — `rattle/compiler/backend/refinement`

<https://github.com/anthropics/rattle>
<https://github.com/anthropics/rattle/tree/main/rattle/compiler/backend/refinement>

- Rattle is a "Rust-like, dependently-typed language" for end-to-end verification of general-purpose
  programs down to the executable's bytes on the target processor. Three artifacts: `rattle/`
  (language, compiler, program logic, stdlib), `antt/` (the dependent type theory / proof assistant
  the contracts are written in), `x86-model/` (a formal model of x86 and Linux processes in both
  Lean and AnTT). Research preview; "not maintained and not accepting contributions"; not security
  audited.
- Contracts are `requires`/`ensures` in AnTT on functions; MIR has fully defined formal semantics;
  a function's contracts become proof obligations over its MIR, and each backend must prove it
  preserves the original program's semantics. The surface-language frontend is *trusted* (the
  surface language has no defined semantics yet).
- The refinement folder defines `IsCompiledFrom`: "the theorem that each backend's source proves
  about a verified build's executable, which carries those contracts down to a process on our model
  of x86-64 and Linux." Concretely: every fair run of the executable corresponds to a fair run of
  its MIR unless the process is killed; each thread makes the same system calls (apart from the
  runtime's own for memory, threads, waiting), requests and replies come in the same order, and
  both runs end the same way. Since runs may be infinite this preserves termination and deadlock
  freedom as well as safety, with an overflow counted as terminating.
- Scope restriction that matters here: "the theorem only applies to programs whose MIR can't fault,
  which is what verifying a program establishes, and it doesn't cover programs with foreign code."
- Stated limits: the executable may abort for lack of stack at any call or lack of table room, and
  "an executable that overflows immediately therefore satisfies the theorem"; Linux may refuse
  memory or thread requests; signals may kill the process at any time; the theorem describes the
  calls a program makes, not their effect on the world, and a call may hang unless the claim assumes
  it returns; nothing bounds run time.
- Stated assumptions: the x86-64/Linux model is trusted and tested, not proved, against the real
  machine, and "has a few known or suspected bugs and misses some rare executions"; processor is
  x86-64-v3 (AVX-512 if the build asks); kernel behaves as Linux 6.18 intends and neither has bugs;
  no thread starvation; the executable doesn't change while it runs and no uprobe is attached; the
  program doesn't open its own memory via `/proc/self/mem` or special files; fds 0–2 open; no
  seccomp filter blocks a reachable syscall; only `SIGPIPE`, subscribed, and ordinary fatal signals
  arrive; vDSO `clock_gettime` uses at most 4,088 bytes of stack; the newly-mapped-memory condition
  argument is "not machine-checked".
- Key files: `Behavior.antt` (observable behaviour of a run), `linux/specs/Executable.antt`
  (`IsCompiledFrom`), `linux/specs/Claim.antt` (what `main`'s contract means for the process),
  `codegen/specs/Program.antt` (`IsBuiltFrom`); `DETAILS.md` has the full assumption lists and a
  proof outline. The theorem's statement, MIR's semantics and the claims it cites are themselves
  in the trusted base.
- Also relevant from the README: the toolchain bootstrap depends on AnTT, which is currently
  unverified; "theorems about Rattle's compiler do not strictly carry over to the `rattle`
  executable since it statically links AnTT and musl"; only x86-64 Linux without glibc is supported;
  and FFI calls "take their declared contract as an axiom, and no theorem covers the resulting
  executable."
- The README demos claim a verified compiler from a small expression language to x86 executables, a
  verified zlib (with inline AVX-512 assembly proved), and a verified ray tracer proved from the
  physics over real numbers down to floating point, SIMD and threads.

## 4. Fireworks Ultra-fast Buildathon rules

<https://ultra-fast-buildathon.fireworks.ai/rules> (scraped 18 Dec 2026; page cache dated 18 Dec 2026)

- Event: December 14–20, 2026, online, live kickoff Monday 14 December. These rules cover the
  **Startup and Indie Team tracks**. Registration is per-builder, must be approved before competing,
  and must use the email address used or planned for Fireworks Nexus; minimum age 18.
- Both tracks accept solo builders and teams of up to five. Submit each project once under your
  chosen track and model, listing every builder; a team designates one submitter, and every
  teammate must add their own Nexus proof and confirm before one person submits.
- The challenge: "Build a new project with Fireworks Nexus during the event." Connect a coding agent
  to Nexus; choose **Nexus Auto with open and closed models**, or the **Fireworks-hosted
  open-weight-only option**. Every project must demonstrate Nexus use for meaningful work and
  explain how that work contributed to the result, and must show what was built, what happens when
  it runs, and "any limits a judge should know about".
- Existing work: use only material you have permission to use and share; "identify substantial prior
  work and credit third-party contributions"; explain which parts your team built during the
  buildathon. AI coding assistants are allowed, but material AI assistance must be disclosed and you
  must be ready to explain the implementation and results.
- Deadline: the build period starts Monday 14 December and submissions close **Sunday 20 December
  8:59 PM PST / Monday 21 December 04:59 UTC**. Keep a timestamped copy; judges assess the version
  submitted by the cutoff. Judging is planned for Monday 21 December; final criteria and weights are
  pending.
- Required materials (Section 6): project overview of up to **180 characters** describing intended
  user, problem and approach; a **public GitHub repository**; a **demo video** that explains the
  problem, runs the project on a real input on screen, and shows a specific use of Nexus;
  builder/track/coding-agent/Nexus-model information; and **private Nexus usage proof** — "two
  redacted screenshots from their own registered Nexus account": first **Analytics → Usage** with
  the usage chart, total tokens and model names, then **Savings** with estimated savings and spend,
  showing build dates when visible, plus a short note on how Nexus activity contributed.
- Narration rule: the demo video "must include a human speaker explaining your project"; native
  language is fine; **AI-generated voiceovers are strictly prohibited and make your submission
  ineligible**.
- Evidence honesty (Section 8): "Show a real run, save the evidence, and distinguish measured results
  from estimates. Explain material limitations." Keep credentials, private prompts and payment
  details out of the proof; use the designated private channel for usage evidence; organizers must
  be able to match account and usage to the entry (signup or subscription activation alone is
  insufficient); fabricated usage, results or contributions may disqualify.
- Judging (Section 9): "Verified Nexus use is a requirement for prize eligibility. Token count,
  spend, and estimated savings earn no judging points." Prize eligibility also requires that
  organizers can verify Nexus use (Section 11).

## Where CertHead differs

- **Rattle, not Lean, and not a rounding model.** verified-progress proves its selection lemmas in
  Lean over integers and explicitly leaves the kernel's error bound and IEEE rounding outside the
  checker (argued on paper, then tested); LeanSonic proves its seven theorems in Lean and reaches
  the kernels by SASS audit plus memcheck plus planted faults. CertHead's proposal is to prove the
  *running CPU kernel computes valid bounds* in Rattle, where the contract is over MIR and the
  refinement backend carries it to a modelled x86-64 Linux executable (`IsCompiledFrom`). That is a
  strictly different trust chain: no assumed kernel error model, no SASS-audit hop.
- **What the reference score is.** verified-progress targets the stock SGLang GPU kernel's token
  (FP32 sums in kernel-chosen order, rounded to BF16, first-index ties) and reports the
  exact-arithmetic winner differs at ~0.5% of positions; CertHead targets "a specified dense FP32
  reduction, including tie-breaking" and freezes exact multiply-add and reduction order in its
  contract (proposal step 2). CertHead therefore picks the easier-to-state reference; the prior work
  shows that choice is a real one, not a formality.
- **Prior art on the mechanism, not on the proof target.** The README of verified-progress states
  certified greedy screening of an LM head is prior art, and LeanSonic already ships a certified
  proxy head with lexicographic lowest-ID tie-breaking and a suspect-count fallback — both closer to
  CertHead's algorithm than the proposal's "screens INT8 rows / proves selection rules" framing
  suggests. LeanSonic's `certified_lex_argmax_eq_full_exact` and
  `stage4_graph_safe_fallback_exact` cover exactly the selection and fallback steps CertHead lists
  as its step 4, so CertHead's new claim must rest on the bound-computation proof, not on selection.
- **Platform and scale.** Prior work is GPU-specific and large: SGLang on a GH200 with Qwen3.5-4B
  (verified-progress) and Blackwell `sm_120a` NVFP4 Tensor Core kernels on 200k–248k vocabularies
  (LeanSonic), with served gains of 1.3–4.6% at c = 1 and losses at higher concurrency. CertHead
  targets a single CPU thread, batch one, SmolLM2-135M / Pythia-14M / Qwen2.5-0.5B, and the
  proposal's own evidence table already reports 9.3–18.8% full-loop gains — an order of magnitude
  more than the GPU head's share of a step, because on CPU the head is a larger fraction.
- **Fallback and ties.** All three keep a fallback path: verified-progress runs the stock head on
  undecided positions (0.28%–1.46%), LeanSonic runs full-vocabulary Stage 4 above 16,384 suspects,
  CertHead runs the original dense scorer when too many rows survive. CertHead's extra condition is
  the strict inequality: a competitor is discarded only if its upper bound is *strictly below* the
  rescored winner, keeping possible ties — matching LeanSonic's lexicographic argument.
- **Not lossless compression.** verified-progress and LeanSonic both leave the transformer untouched
  and only replace the head, which is the same boundary CertHead draws; but the proposal adds an
  explicit negative result (in its 4-bit body experiment the *original* head changed its decision at
  362 of 896 positions) that neither prior source reports.
- **Rattle's limits apply to CertHead's claim.** `IsCompiledFrom` does not cover foreign code, and
  Rattle's FFI contracts are axioms with no theorem over the resulting executable — which is why the
  proposal keeps "foreign code outside the verified executable" and scopes out PyTorch, GPU
  execution, sampling, training and parity with arbitrary inference engines. The refinement
  README's other limits (an immediately-overflowing executable satisfies the theorem; nothing bounds
  run time; the x86/Linux model is tested, not proved) are worth stating in any final claim.
- **Nexus/process, not mathematics, is what the rules check.** The buildathon requires two redacted
  Nexus screenshots, a human-narrated demo, disclosed AI assistance and credited prior work; none of
  that is satisfied by a proof. The proposal's Nexus contribution is scoped to steps 3–4 (implement
  the arithmetic against the frozen contract, generate adversarial cases) and to preserving a
  genuine failure plus its fix.

## Rules checklist

- [ ] Register individually with the Nexus email, get approval; both builders (if a team) match
      track and model category.
- [ ] Start the project inside the build period (from Mon 14 Dec 2026); submit by
      **Sun 20 Dec 2026 8:59 PM PST / Mon 21 Dec 04:59 UTC**.
- [ ] Public GitHub repository, submitted version left accessible through judging.
- [ ] Project overview ≤ 180 characters (intended user, problem, approach).
- [ ] Demo video with a **human speaker** (no AI voiceover), running the project on a real input and
      showing a specific use of Nexus.
- [ ] Builder list, track (Indie), coding agent, Nexus model option.
- [ ] Two redacted Nexus screenshots per builder: Analytics → Usage (chart, total tokens, model
      names) and Savings (estimated savings, spend), plus a note on how Nexus activity contributed.
- [ ] Evidence honesty: real run saved, measured results separated from estimates, material
      limitations stated (proposal's step 6–7 measurements and the 0.28%/1.46%-style fallback rate
      belong here).
- [ ] Credit prior work and state which parts were built during the buildathon; disclose AI
      assistance (this file and the proposal's "What would be new?" section cover the credit).
- [ ] No credentials, private prompts or payment details in public links or the demo.
