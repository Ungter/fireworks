interface Source {
  id: string
  title: string
  links: { label: string; href: string }[]
  meta: string
  bullets: string[]
}

const sources: Source[] = [
  {
    id: 'verified-progress',
    title: 'SamMausberg/verified-progress',
    links: [{ label: 'github.com/SamMausberg/verified-progress', href: 'https://github.com/SamMausberg/verified-progress' }],
    meta: 'README only, scraped 18 Dec 2026 (not paper/paper.pdf)',
    bullets: [
      'Preprint, October 2026, one author, explicitly not peer reviewed, plus a repo of exact-arithmetic references, Lean files and SGLang serving measurements on Qwen3.5-4B on one NVIDIA GH200.',
      'Same method shape CertHead proposes: an INT8 copy of the head bounds every entry’s score, the few entries that could still win are recomputed exactly, and undecided positions run the stock head.',
      'The contract is stated against the stock engine’s token (FP32 sums in kernel order, rounded to BF16, first index among equal maxima), not an ideal FP32 sum; exact arithmetic differs from the engine’s token at about 0.5% of greedy positions.',
      'The proof needs a bound on that kernel’s rounding error, which no vendor documents, so two error models (conservative and Hopper) are tested and “neither is established for all inputs”; a failed certificate costs time, not agreement.',
      'Machine-checked (Appendix A.10): Lean 4.19.0 elaborates CertifiedArgmax.lean, DecisionGuards.lean and StockDecision.lean with no sorry, admit or added axiom, over scaled integers. Outside the checker: IEEE rounding itself, the kernel’s error bound, exponentials and probability (formal/STATUS.md).',
      'Measured: about 1.8 entries recomputed per decision over 60,000 captured decode positions, with 0.28% (Hopper) and 1.46% (conservative) of positions left to the stock head; served gains 1.3–4.6% at concurrency 1 and a 1.0–3.0% loss at c = 2–8. The README states certified greedy screening of an LM head is prior art.',
    ],
  },
  {
    id: 'leansonic',
    title: 'tjm8874/LeanSonic — PR #327',
    links: [
      { label: 'github.com/tjm8874/LeanSonic/pull/327', href: 'https://github.com/tjm8874/LeanSonic/pull/327' },
      { label: 'github.com/tjm8874/LeanSonic', href: 'https://github.com/tjm8874/LeanSonic' },
    ],
    meta: 'merged 29 Nov 2026, +5191 / −144',
    bullets: [
      'LeanSonic is described by its README as a Lean 4-verified, zero-dependency Rust and CUDA inference engine for NVIDIA Blackwell GPUs (sm_120a/sm_121a) aiming at 0-ULP parity with solo decode; the README claims 5,474 Lean 4 theorems across 68 modules with 0 sorry and 0 custom axioms.',
      'PR #327 implements a “clean-room, Lean 4-verified 0-ULP Certified Proxy Greedy LM Head”: an NVFP4 Tensor Core proxy, an IEEE-754 outward-rounded Cauchy–Schwarz residual envelope, exact lowest-ID lexicographic tie-breaking, and a full-vocabulary Stage 4 fallback above 16,384 suspect rows. Targets 200k–248k vocabularies (Inkling-2-Mini, Qwen3.8-Flash-Next).',
      'Gate 1 is the proof: spec/LeanSonic/Proofs/CertifiedHead.lean, checked for 0 sorry, 0 custom axiom and 0 Lean.ofReduceBool. The seven listed theorems include certified_upper_bound_sound, pruned_row_cannot_win_lex_argmax, certified_lex_argmax_eq_full_exact and stage4_graph_safe_fallback_exact.',
      'What carries the proof to the kernels is not a proof: Gate 2 is a static and --cubin SASS audit across 5 cubins, Gate 3 a numerical regression plus compute-sanitizer memcheck with six planted faults. The theorems are stated over ideal outward-rounded operations; that the PTX emits them is audited, not proved.',
      'Gate 4 numbers are reported by the PR author from ABBA × 5 runs on Blackwell cards: standalone head 1.67× at M=1 and up to 7.34× at M=16, real-model end-to-end gains of +0.49% to +3.40%, all claimed 100% 0-ULP.',
      'Caveats from the scrape: several GitHub page fragments failed to load, the PR conversation held only the author’s summary, and CertifiedHead.lean itself was not read.',
    ],
  },
  {
    id: 'rattle',
    title: 'anthropics/rattle — compiler/backend/refinement',
    links: [
      { label: 'github.com/anthropics/rattle', href: 'https://github.com/anthropics/rattle' },
      {
        label: 'rattle/compiler/backend/refinement',
        href: 'https://github.com/anthropics/rattle/tree/main/rattle/compiler/backend/refinement',
      },
    ],
    meta: 'research preview; not maintained, not security audited',
    bullets: [
      'Rattle is a “Rust-like, dependently-typed language” for end-to-end verification of general-purpose programs down to the executable’s bytes on the target processor: rattle/ (language, compiler, program logic, stdlib), antt/ (the dependent type theory) and x86-model/ (a Lean and AnTT model of x86 and Linux processes).',
      'Contracts are requires/ensures in AnTT on functions; they become proof obligations over MIR, and each backend must prove it preserves the original program’s semantics. The surface-language frontend is trusted.',
      'The refinement folder defines IsCompiledFrom: every fair run of the executable corresponds to a fair run of its MIR unless the process is killed — same system calls in the same order, same ending — preserving safety, termination and deadlock freedom, with overflow counted as terminating.',
      'The theorem only applies to programs whose MIR cannot fault, and does not cover programs with foreign code; FFI contracts are axioms with no theorem over the resulting executable.',
      'Stated limits: an executable that overflows immediately satisfies the theorem; nothing bounds run time; the x86-64/Linux model is trusted and tested, not proved, against the real machine and has a few known or suspected bugs.',
      'Key files: Behavior.antt, linux/specs/Executable.antt (IsCompiledFrom), linux/specs/Claim.antt, codegen/specs/Program.antt (IsBuiltFrom); DETAILS.md carries the full assumption lists.',
    ],
  },
  {
    id: 'rules',
    title: 'Fireworks Ultra-fast Buildathon rules',
    links: [{ label: 'ultra-fast-buildathon.fireworks.ai/rules', href: 'https://ultra-fast-buildathon.fireworks.ai/rules' }],
    meta: 'Startup and Indie tracks, scraped 18 Dec 2026',
    bullets: [
      'Register per-builder with the email used for Fireworks Nexus, approval required, age 18+; solo or teams of up to five, one submission per project, every teammate confirming their own Nexus proof.',
      'Build a new project with Fireworks Nexus during the event on Nexus Auto (open and closed models) or the Fireworks-hosted open-weight-only option; demonstrate Nexus for meaningful work, show what was built, what happens when it runs, and any limits a judge should know about.',
      'Credit substantial prior work and third-party contributions, state which parts were built during the buildathon; AI coding assistants are allowed but material AI assistance must be disclosed and the implementation explainable.',
      'Build period starts Mon 14 Dec 2026; submissions close Sun 20 Dec 2026 8:59 PM PST / Mon 21 Dec 04:59 UTC; judges assess the version submitted by the cutoff.',
      'Required materials: project overview of at most 180 characters, public GitHub repository, demo video with a human speaker running the project on a real input and showing a specific use of Nexus (AI-generated voiceover makes the submission ineligible), builder/track/agent/model details, and two redacted Nexus screenshots (Analytics → Usage and Savings).',
      'Evidence honesty: show a real run, save the evidence, distinguish measured results from estimates, explain material limitations; fabricated usage, results or contributions may disqualify. Verified Nexus use is required for prize eligibility.',
    ],
  },
]

const differences: { head: string; text: string }[] = [
  {
    head: 'Rattle, not Lean, and not a rounding model.',
    text: 'verified-progress proves its selection lemmas in Lean over integers and leaves the kernel error bound and IEEE rounding outside the checker; LeanSonic reaches its kernels by SASS audit plus memcheck plus planted faults. CertHead proposes proving the running CPU kernel computes valid bounds in Rattle, where contracts are over MIR and the refinement backend carries them to a modelled x86-64 Linux executable (IsCompiledFrom) — no assumed kernel error model, no SASS-audit hop.',
  },
  {
    head: 'What the reference score is.',
    text: 'verified-progress targets the stock SGLang GPU kernel’s token and reports the exact-arithmetic winner differing at about 0.5% of positions; CertHead targets a specified dense FP32 reduction including tie-breaking and freezes multiply-add and reduction order in its contract. CertHead picks the easier-to-state reference, which is a real choice, not a formality.',
  },
  {
    head: 'Prior art on the mechanism, not on the proof target.',
    text: 'verified-progress’s README calls certified greedy screening of an LM head prior art, and LeanSonic already ships a certified proxy head with lexicographic lowest-ID tie-breaking and a suspect-count fallback. CertHead’s new claim must rest on the bound-computation proof, not on selection.',
  },
  {
    head: 'Platform and scale.',
    text: 'Prior work is GPU-specific and large (SGLang on a GH200 with Qwen3.5-4B; Blackwell NVFP4 kernels on 200k–248k vocabularies) with served gains of 1.3–4.6% at c = 1 and losses at higher concurrency. CertHead targets one CPU thread, batch one, SmolLM2-135M / Pythia-14M / Qwen2.5-0.5B, where the head is a larger fraction of the step.',
  },
  {
    head: 'Fallback and ties.',
    text: 'All three keep a fallback path (stock head on 0.28–1.46% of positions; full-vocabulary Stage 4 above 16,384 suspects; the original dense scorer). CertHead adds the strict inequality: a competitor is discarded only if its upper bound is strictly below the rescored winner, keeping possible ties.',
  },
  {
    head: 'Not lossless compression.',
    text: 'All three replace only the head, but the proposal adds a negative result neither prior source reports: with a 4-bit body, the original head changed its decision at 362 of 896 positions.',
  },
  {
    head: 'Rattle’s limits apply to CertHead’s claim.',
    text: 'IsCompiledFrom does not cover foreign code and Rattle’s FFI contracts are axioms, which is why the proposal keeps foreign code outside the verified executable and scopes out PyTorch, GPU execution, sampling and training.',
  },
  {
    head: 'Nexus and process, not mathematics, is what the rules check.',
    text: 'Two redacted Nexus screenshots, a human-narrated demo, disclosed AI assistance and credited prior work are required; the proposal scopes Nexus work to steps 3–4 (implement the arithmetic against the frozen contract, generate adversarial cases) and preserving a genuine failure with its fix.',
  },
]

const checklist: string[] = [
  'Register individually with the Nexus email, get approval; both builders match track and model category.',
  'Start the project inside the build period (from Mon 14 Dec 2026); submit by Sun 20 Dec 2026 8:59 PM PST / Mon 21 Dec 04:59 UTC.',
  'Public GitHub repository, submitted version left accessible through judging.',
  'Project overview of at most 180 characters: intended user, problem, approach.',
  'Demo video with a human speaker (no AI voiceover), running the project on a real input and showing a specific use of Nexus.',
  'Builder list, track (Indie), coding agent, Nexus model option.',
  'Two redacted Nexus screenshots per builder: Analytics → Usage (chart, total tokens, model names) and Savings (estimated savings, spend), plus a note on how Nexus activity contributed.',
  'Evidence honesty: real run saved, measured results separated from estimates, material limitations stated.',
  'Credit prior work, state which parts were built during the buildathon, disclose AI assistance.',
  'No credentials, private prompts or payment details in public links or the demo.',
]

export default function PriorWork() {
  return (
    <>
      <h1>Prior work behind CertHead</h1>
      <p className="lead">
        Sources read on 18 December 2026 for proposal 04. Every bullet states only what the cited page says;
        where a claim comes from a project’s own summary rather than from code or proofs read directly, the
        bullet says so.
      </p>

      <div className="grid2">
        {sources.map((s) => (
          <div className="card" key={s.id}>
            <h3>{s.title}</h3>
            <div className="ctl-row" style={{ marginBottom: 8 }}>
              {s.links.map((l) => (
                <a key={l.href} href={l.href} target="_blank" rel="noreferrer" className="mono" style={{ fontSize: 12.5 }}>
                  {l.label}
                </a>
              ))}
            </div>
            <p className="hint" style={{ marginTop: 0, marginBottom: 8 }}>
              {s.meta}
            </p>
            <ul style={{ margin: 0, paddingLeft: 18, color: 'var(--muted)', fontSize: 13.5 }}>
              {s.bullets.map((b, i) => (
                <li key={i} style={{ marginBottom: 6 }}>
                  {b}
                </li>
              ))}
            </ul>
          </div>
        ))}
      </div>

      <div className="card">
        <h3>Where CertHead differs</h3>
        <ul style={{ margin: 0, paddingLeft: 18, fontSize: 13.5 }}>
          {differences.map((d) => (
            <li key={d.head} style={{ marginBottom: 8 }}>
              <b>{d.head}</b> <span style={{ color: 'var(--muted)' }}>{d.text}</span>
            </li>
          ))}
        </ul>
      </div>

      <div className="card">
        <h3>Rules checklist</h3>
        <ul className="mono" style={{ margin: 0, paddingLeft: 0, listStyle: 'none', fontSize: 13, color: 'var(--muted)' }}>
          {checklist.map((c, i) => (
            <li key={i} style={{ marginBottom: 6 }}>
              <span style={{ color: 'var(--warn)', marginRight: 8 }}>☐</span>
              {c}
            </li>
          ))}
        </ul>
      </div>

      <div className="note">
        <b>Disclosure:</b> AI assistance was used to build this demo and to draft this summary; it is disclosed
        per the buildathon rules, and the underlying numbers come from the C++ prototype and the sources cited
        above.
      </div>
      <div className="footer">
        Sources read on 18 December 2026. Prior-work notes live in <span className="mono">docs/prior-work.md</span>;
        the proposal is <span className="mono">docs/proposal-04-certhead.md</span>.
      </div>
    </>
  )
}
