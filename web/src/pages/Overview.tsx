import results from '../../../experiments/certhead-results.json'

interface ModelRow {
  name: string
  full: string
  shape: string
  positions: number
  seedErrors: number
  decisionErrors: number
  meanSurvivors: number
  p95: number
  max: number
  fallbacks: number
  headSpeedup: number
  loopGain: number
}

const rows: ModelRow[] = results.experiments.map((e) => {
  const [vocab, dim] = e.shape
  const [, p95, max] = e.w8.survivors_p50_p95_max
  return {
    name: e.model.split('/').pop() ?? e.model,
    full: e.model,
    shape: `${vocab ?? 0}×${dim ?? 0}`,
    positions: e.prompts * e.steps_per_prompt,
    seedErrors: e.w8.seed_errors,
    decisionErrors: e.w8.decision_errors,
    meanSurvivors: e.w8.mean_survivors,
    p95: p95 ?? 0,
    max: max ?? 0,
    fallbacks: e.w8.fallback,
    headSpeedup: e.head.median_speedup,
    // Same convention as the report's "full-loop throughput gain": speedup − 1.
    loopGain: (e.live.median_speedup - 1) * 100,
  }
})

const totalPositions = rows.reduce((a, m) => a + m.positions, 0)
const totalMatched = totalPositions - rows.reduce((a, m) => a + m.decisionErrors, 0)

const steps: { n: number; title: string; text: string }[] = [
  {
    n: 1,
    title: 'Keep the original weights',
    text: 'Build a smaller INT8 copy of the output head and record how much each row changed.',
  },
  {
    n: 2,
    title: 'Score every token cheaply',
    text: 'Compute an upper bound on what the original scorer could return for each token, including rounding error.',
  },
  {
    n: 3,
    title: 'Rescore the apparent winner',
    text: 'Discard a competitor only if its upper bound is strictly below that score. Keep possible ties.',
  },
  {
    n: 4,
    title: 'Return the winner, or fall back',
    text: 'Rescore the survivors and return the lowest token ID among equal winners. If too many rows survive, run the original dense scorer instead.',
  },
]

export default function Overview() {
  return (
    <>
      <h1>CertHead</h1>
      <p className="lead">
Speed up greedy decoding without changing the winning token. Our edge target is <b>LFM3-1.7B</b>.
          This demo shows the INT8 prototype on smaller models.
      </p>
      <div className="ctl-row">
        <span className="chip ok">C++ prototype: 3 models</span>
        <span className="chip ok">{`${totalMatched}/${totalPositions} decisions matched`}</span>
        <span className="chip warn">Running kernel proof: open</span>
        <span className="chip accent">web demo: TS port, runs in your browser</span>
      </div>

      <div className="card">
        <h3>Who needs it</h3>
        <p>
          A developer runs a local coding model in CI and compares its output with saved token sequences. They
          want faster runs without having to investigate whether a changed answer came from their code or the
          inference optimization. CertHead would replace just the step that chooses the next token, leaving the
          model body and its cache untouched.
        </p>
        <p className="hint">
<b>LFM3-1.7B baseline (contract v2):</b> width 2,048, INT6 proxy, depth D ≤ 69 — 384 positions
            replayed through the C++ oracle with 0 decision errors and 0 bound violations (4 seed errors
            rescued, mean 4.31 rows rescored). The tied Q6_K head of the official Q4_K_M GGUF was screened
            against a NumPy emulation of llama.cpp’s Q6_K×Q8_K kernel on the same vectors (certificate
            computed on the Q8_K-reconstructed input): 0 violations, 0 mismatches. A patch on pinned
            llama.cpp screens that head in place: 16 prompts × 24 steps gave 384/384 tokens identical to
            stock llama.cpp — measured, not proved; see <a href="/docs/certified-greedy-report.md">the report</a>.
        </p>
      </div>

      <h2>How the INT8 prototype works</h2>
      <div className="grid2">
        {steps.map((s) => (
          <div className="card" key={s.n}>
            <h3>
              <span className="mono" style={{ color: 'var(--accent)' }}>
                {s.n}.
              </span>{' '}
              {s.title}
            </h3>
            <p style={{ margin: 0, color: 'var(--muted)' }}>{s.text}</p>
          </div>
        ))}
      </div>
      <div className="formula">
        discard candidate j &nbsp;⇔&nbsp; U_j &lt; s* &nbsp;&nbsp; (strict inequality: ties survive)
      </div>
      <div className="note" style={{ marginTop: 12 }}>
        <b>Not lossless INT8 compression of the full model.</b> This trades extra memory for less data read per
        decision. Changing the transformer’s weights can change the input to CertHead: in our 4-bit body
        experiment, even the original output head changed its decision at 362 of 896 positions.
      </div>

      <h2 style={{ marginTop: 22 }}>Evidence so far</h2>
      <div className="card">
        <table className="t">
          <thead>
            <tr>
              <th>Model</th>
              <th className="num">Wrong winners after INT8 alone</th>
              <th className="num">After rescoring</th>
              <th className="num">Mean rows rescored</th>
              <th className="num">Head speedup</th>
              <th className="num">Loop gain</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((m) => (
              <tr key={m.full}>
                <td className="mono">
                  {m.name}
                  <span style={{ color: 'var(--muted)' }}> · {m.shape}</span>
                </td>
                <td className="num">{`${m.seedErrors} / ${m.positions}`}</td>
                <td className="num">{`${m.decisionErrors} / ${m.positions}`}</td>
                <td className="num">
                  {m.meanSurvivors.toFixed(2)}
                  <span style={{ color: 'var(--muted)' }}>{` (p95 ${m.p95.toFixed(1)}, max ${m.max})`}</span>
                </td>
                <td className="num">{`${m.headSpeedup.toFixed(2)}×`}</td>
                <td className="num">{`${m.loopGain.toFixed(1)}%`}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <p className="hint">
          Single CPU thread, batch 1, 16 prompts per model, against our packed dense scorer; loop gain is the
          full-loop throughput improvement (prompt processing included, loading and proxy construction
          excluded). Small-sample measurements, not projected Rattle performance. See{' '}
          <a href="/docs/certified-greedy-report.md">docs/certified-greedy-report.md</a> in the repo.
        </p>
        <div className="legend">
          <span>
            <span className="sw" style={{ background: 'var(--ok)' }} />
            INT8 screen alone: {rows.reduce((a, m) => a + m.seedErrors, 0)} wrong winners
          </span>
          <span>
            <span className="sw" style={{ background: 'var(--accent)' }} />
            after rescoring: {rows.reduce((a, m) => a + m.decisionErrors, 0)} wrong winners in{' '}
            {totalPositions} positions
          </span>
        </div>
      </div>

      <div className="card">
        <h3>What is new here</h3>
        <p>
          <a href="https://github.com/SamMausberg/verified-progress">verified-progress</a> already screens INT8
          rows, but proves only the decision lemmas — the kernel’s rounding-error bound and IEEE rounding stay
          outside its checker. <a href="https://github.com/tjm8874/LeanSonic/pull/327">LeanSonic PR #327</a>{' '}
          already proves the selection rules given valid bounds, and reaches the kernels by SASS audit rather
          than proof.
        </p>
        <p style={{ marginBottom: 0 }}>
          CertHead’s goal is to prove that the <b>running CPU kernel computes valid bounds</b>, not to assume
          them: for a supported hidden vector and packed weights, every ID CertHead emits must equal the ID
          from a specified dense FP32 reduction, including tie-breaking. Rattle’s{' '}
          <a href="https://github.com/anthropics/rattle/tree/main/rattle/compiler/backend/refinement">
            verified refinement backend
          </a>{' '}
          can carry that contract to a modelled x86-64 Linux executable.
        </p>
      </div>

      <div className="note warn">
<b>Scope:</b> the browser runs a TypeScript demo locally. The table reports C++ results; the LFM3
          numbers are measurements on saved vectors, not proved kernel bounds. The
          <a href="/docs/rattle-proof-status.md"> arithmetic and selection proofs</a> cover the contract
          arithmetic (now at width 2,048 and D ≤ 69), not the running kernel.
          Model inference, sampling and parity with other engines are outside the claim.
      </div>

      <h2 style={{ marginTop: 22 }}>Ship criteria</h2>
      <div className="grid3">
        <div className="card">
          <h3>
            <span className="chip ok">verified accelerator</span>
          </h3>
          <p style={{ margin: 0, color: 'var(--muted)' }}>
            The numerical proof checks without assuming its conclusion, every tested ID matches, and
            LFM3-1.7B throughput improves by at least 5% end to end within the device’s RAM budget.
              For GGUF, compare against stock llama.cpp on the same file.
          </p>
        </div>
        <div className="card">
          <h3>
            <span className="chip accent">verified reference</span>
          </h3>
          <p style={{ margin: 0, color: 'var(--muted)' }}>
            If only the proof succeeds, present a verified reference implementation — no speed claim.
          </p>
        </div>
        <div className="card">
          <h3>
            <span className="chip warn">tested prototype</span>
          </h3>
          <p style={{ margin: 0, color: 'var(--muted)' }}>
            If only the benchmark succeeds, present a tested prototype, not a guarantee.
          </p>
        </div>
      </div>
    </>
  )
}
