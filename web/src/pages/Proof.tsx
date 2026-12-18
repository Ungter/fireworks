import { useMemo, useState } from 'react'
import { useDemo } from '../lib/store.tsx'
import { runChunked } from '../lib/async.ts'
import { buildSynthetic } from '../lib/synthetic.ts'
import { HONEST, CertHead, type Sabotage } from '@core/certhead/index.ts'

interface CraftedRow {
  name: string
  dense: number
  honest: number
  dropTies: number
  skipSeedRescore: number
  incumbentTies: number
  shrink: number
}

/** The deterministic sabotage failures from test/core.test.ts, replayed live. */
function craftedCases(): CraftedRow[] {
  const rows: CraftedRow[] = []
  // 1. test_head fixture: exact tie at 0.5 between row 0 and rows 1..32;
  //    the proxy seed is row 1, the certified winner is row 0 (lowest ID).
  {
    const w = new Float32Array(512 * 128)
    for (let i = 1; i <= 32; i++) {
      w[i * 128] = 0.5
      w[i * 128 + 1] = 1
    }
    w[0] = 0.5
    const x = new Float32Array(128)
    x[0] = 1
    const head = CertHead.fromFloat32(w, 512, 128, true, 8)
    const dense = head.dense(x)
    rows.push({
      name: '32-row tie · seed 1, winner 0',
      dense,
      honest: head.screen(x).token,
      dropTies: head.screen(x, { sabotage: { dropTies: true } }).token,
      skipSeedRescore: head.screen(x, { sabotage: { skipSeedRescore: true } }).token,
      incumbentTies: head.screen(x, { sabotage: { incumbentTies: true } }).token,
      shrink: head.screen(x, { sabotage: { shrinkRadius: 0.25 } }).token,
    })
  }
  // 2. aligned-residual trap: 245/64 with a -127/16 companion forces an exact
  //    2^-4 scale and a 2^-6 residual aligned with x; the seed scores 489/128.
  {
    const v = 16
    const d = 32
    const w = new Float32Array(v * d)
    w[2 * d] = 245 / 64
    w[2 * d + 1] = -127 / 16
    w[9 * d] = 489 / 128
    const x = new Float32Array(d)
    x[0] = 1
    const head = CertHead.fromFloat32(w, v, d, false, 8)
    const dense = head.dense(x)
    rows.push({
      name: 'aligned residual · seed 9, winner 2',
      dense,
      honest: head.screen(x).token,
      dropTies: head.screen(x, { sabotage: { dropTies: true } }).token,
      skipSeedRescore: head.screen(x, { sabotage: { skipSeedRescore: true } }).token,
      incumbentTies: head.screen(x, { sabotage: { incumbentTies: true } }).token,
      shrink: head.screen(x, { sabotage: { shrinkRadius: 0.25 } }).token,
    })
  }
  return rows
}

type Sab = Partial<Sabotage>

interface RunStats {
  label: string
  positions: number
  rowsChecked: number
  violations: number
  mismatches: number
  maxRatio: number
}

export function Proof() {
  const { data } = useDemo()
  const [runs, setRuns] = useState<RunStats[]>([])
  const [busy, setBusy] = useState<string | null>(null)
  const [progress, setProgress] = useState(0)
  const [sabotage, setSabotage] = useState<Sab>({})

  const addRun = (s: RunStats) => setRuns((r) => [s, ...r.slice(0, 7)])
  const crafted = useMemo(() => craftedCases(), [])

  const auditVector = async () => {
    setBusy('auditing one vector')
    const x = data.fixtures.vectors[0]!
    const res = await Promise.resolve(data.head.screen(x, { audit: true }))
    addRun({
      label: 'audit · fixture vector 0',
      positions: 1,
      rowsChecked: data.head.v,
      violations: res.audit!.violations,
      mismatches: res.token === data.head.dense(x) ? 0 : 1,
      maxRatio: res.audit!.maxRatio,
    })
    setBusy(null)
  }

  const auditAll = async () => {
    setBusy('verifying every fixture position')
    const { head, fixtures } = data
    const n = fixtures.tokens.length
    let violations = 0
    let mismatches = 0
    let maxRatio = 0
    await runChunked(
      n,
      2,
      (i) => {
        const res = head.screen(fixtures.vectors[i]!, { audit: true })
        violations += res.audit!.violations
        if (res.token !== fixtures.tokens[i]) mismatches++
        if (res.audit!.maxRatio > maxRatio) maxRatio = res.audit!.maxRatio
      },
      (done) => setProgress(done / n),
    )
    addRun({
      label: `audit · all ${n} positions`,
      positions: n,
      rowsChecked: n * head.v,
      violations,
      mismatches,
      maxRatio,
    })
    setProgress(0)
    setBusy(null)
  }

  const attack = async () => {
    setBusy('adversarial search on a crafted head')
    const synth = buildSynthetic()
    const { head } = synth
    const d = head.d
    const vectors: Float32Array[] = []
    // crafted: domain edges, extreme codes, ties, aligned residuals
    vectors.push(new Float32Array(d))
    vectors.push(new Float32Array(d).fill(2 ** 20))
    vectors.push(new Float32Array(d).fill(-(2 ** 20)))
    vectors.push(new Float32Array(d).fill(2 ** -40))
    for (let k = 0; k < 24; k++) {
      const x = new Float32Array(d)
      for (let i = 0; i < d; i++) x[i] = (i % 2 === 0 ? 1 : -1) * (k % 3 === 0 ? 16383 : 1) * (1 + (k % 7))
      vectors.push(x)
    }
    // random gaussians
    let seed = 12345
    const rand = () => {
      seed = (seed * 1103515245 + 12345) & 0x7fffffff
      return seed / 0x7fffffff
    }
    for (let k = 0; k < 120; k++) {
      const x = new Float32Array(d)
      for (let i = 0; i < d; i++) x[i] = Math.sqrt(-2 * Math.log(rand() + 1e-9)) * Math.cos(6.2831853 * rand())
      vectors.push(x)
    }
    let violations = 0
    let maxRatio = 0
    let mismatches = 0
    await runChunked(
      vectors.length,
      8,
      (i) => {
        const res = head.screen(vectors[i]!, { audit: true })
        violations += res.audit!.violations
        if (res.audit!.maxRatio > maxRatio) maxRatio = res.audit!.maxRatio
        if (res.token !== head.dense(vectors[i]!)) mismatches++
      },
      (done) => setProgress(done / vectors.length),
    )
    addRun({
      label: `adversarial · ${vectors.length} crafted + random vectors`,
      positions: vectors.length,
      rowsChecked: vectors.length * head.v,
      violations,
      mismatches,
      maxRatio,
    })
    setProgress(0)
    setBusy(null)
  }

  const sabotageReplay = async () => {
    const which = sabotage
    setBusy('replaying 64 positions under the weakened rule')
    const { head, fixtures } = data
    const n = Math.min(64, fixtures.tokens.length)
    let violations = 0
    let mismatches = 0
    let maxRatio = 0
    await runChunked(
      n,
      2,
      (i) => {
        const res = head.screen(fixtures.vectors[i]!, { audit: true, sabotage: which })
        violations += res.audit!.violations
        if (res.token !== fixtures.tokens[i]) mismatches++
        if (res.audit!.maxRatio > maxRatio) maxRatio = res.audit!.maxRatio
      },
      (done) => setProgress(done / n),
    )
    const names = Object.entries(which)
      .filter(([, v]) => (typeof v === 'boolean' ? v : v !== 1))
      .map(([k, v]) => (k === 'shrinkRadius' ? `radius×${v}` : k))
      .join(', ')
    addRun({
      label: `sabotage · ${names || 'honest'} · ${n} positions`,
      positions: n,
      rowsChecked: n * head.v,
      violations,
      mismatches,
      maxRatio,
    })
    setProgress(0)
    setBusy(null)
  }

  const sabActive = Object.entries(sabotage).some(([k, v]) => (k === 'shrinkRadius' ? v !== 1 : v))

  return (
    <div>
      <h1>The guarantee</h1>
      <p className="lead">
        The screen is only correct if the interval it computes actually covers the reference score of every
        row. This page states the bound, then lets you verify it in your browser — and break it on purpose.
      </p>

      <div className="grid2">
        <div className="card">
          <h3>The certified radius</h3>
          <p className="hint" style={{ marginTop: 0 }}>
            For each row <code>w</code> (packed FP16/BF16) and hidden vector <code>x</code>, the INT8 proxy
            produces codes <code>ŵ = scale_w·q_w</code>, <code>x̂ = scale_x·q_x</code> with per-vector scales
            chosen so <code>scale·code</code> is exact in float64. The reference score <code>z</code> is the
            contract FP32 FMA-tree reduction of <code>w·x</code>.
          </p>
          <div className="formula">{`center = scale_w · scale_x · Σ q_w[i]·q_x[i]      (exact int32 sum, fp64 product)

radius = [ (γ·‖w‖ + ‖w − ŵ‖) · ‖x‖
         + ‖ŵ‖ · ‖x − x̂‖
         + |center| · 1e-12 ] · slack + tiny

γ      = (d/32 + 5)·2⁻²⁴ / (1 − (d/32 + 5)·2⁻²⁴)`}</div>
          <p className="hint">
            <b>γ·‖w‖·‖x‖</b> covers the FP32 rounding of the reference reduction tree;{' '}
            <b>‖w−ŵ‖·‖x‖ + ‖ŵ‖·‖x−x̂‖</b> covers both quantization residuals via Cauchy–Schwarz; the last
            two terms absorb the float64 rounding of <code>center</code> itself and subnormal edges. Norms
            are computed exactly in float64 and inflated by <code>slack = 1.0000000001</code>.
          </p>
        </div>

        <div className="card">
          <h3>Why the decision is exact</h3>
          <div className="formula">{`seed   = argmax center                       (cheap, maybe wrong)
score  = z[seed]                            (one exact rescoring)
keep i if  center_i + radius_i ≥ score      (ties are KEPT)
winner = lowest ID among max z over seed ∪ kept

discarded ⇒ z_i ≤ upper_i < score = z_seed ⇒ i lost, provably`}</div>
          <p className="hint">
            If more than v/8 rows survive, the screen gives up and runs the dense scorer — same answer,
            just slower. Weakening any part of this recipe is what the sabotage panel below does.
          </p>
        </div>
      </div>

      <div className="card">
        <h3>Verify it live</h3>
        <div className="ctl-row">
          <button className="btn" onClick={auditVector} disabled={!!busy}>
            audit one vector ({data.head.v.toLocaleString()} rows)
          </button>
          <button className="btn primary" onClick={auditAll} disabled={!!busy}>
            verify all {data.fixtures.tokens.length} positions ({(data.fixtures.tokens.length * data.head.v / 1e6).toFixed(1)}M row checks)
          </button>
          <button className="btn" onClick={attack} disabled={!!busy}>
            adversarial search
          </button>
          {busy && (
            <span className="chip accent">
              <span className="spinner" /> {busy} {progress > 0 && progress < 1 ? `${(progress * 100).toFixed(0)}%` : ''}
            </span>
          )}
        </div>
        {busy && progress > 0 && progress < 1 && (
          <div className="progress">
            <div style={{ width: `${progress * 100}%` }} />
          </div>
        )}
        <table className="t">
          <thead>
            <tr>
              <th>run</th>
              <th className="num">positions</th>
              <th className="num">row checks</th>
              <th className="num">bound violations</th>
              <th className="num">wrong decisions</th>
              <th className="num">worst bound use</th>
            </tr>
          </thead>
          <tbody>
            {runs.map((r, i) => (
              <tr key={i} className={r.violations === 0 && r.mismatches === 0 ? 'hl-ok' : 'hl-bad'}>
                <td>{r.label}</td>
                <td className="num">{r.positions.toLocaleString()}</td>
                <td className="num">{r.rowsChecked.toLocaleString()}</td>
                <td className="num">{r.violations.toLocaleString()}</td>
                <td className="num">{r.mismatches.toLocaleString()}</td>
                <td className="num">{(100 * r.maxRatio).toFixed(1)}%</td>
              </tr>
            ))}
            {runs.length === 0 && (
              <tr>
                <td colSpan={6} className="hint">
                  no runs yet — every button above exercises the same certified arithmetic the demo's
                  selection uses, on real model data.
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>

      <div className="card">
        <h3>Sabotage — what fails when the proof's tie condition is weakened</h3>
        <p className="hint" style={{ marginTop: 0 }}>
          The honest rule is {JSON.stringify(HONEST)}. Flip pieces of it and replay 64 real positions; the
          counters above show bound violations (rows whose interval no longer covers the reference) and
          wrong decisions (tokens that differ from the reference).
        </p>
        <div className="ctl-row">
          <label>
            <input
              type="checkbox"
              checked={sabotage.dropTies === true}
              onChange={(e) => setSabotage((s) => ({ ...s, dropTies: e.target.checked }))}
            />{' '}
            drop bound ties (keep only if upper &gt; score)
          </label>
          <label>
            <input
              type="checkbox"
              checked={sabotage.skipSeedRescore === true}
              onChange={(e) => setSabotage((s) => ({ ...s, skipSeedRescore: e.target.checked }))}
            />{' '}
            trust the proxy seed score
          </label>
          <label>
            <input
              type="checkbox"
              checked={sabotage.incumbentTies === true}
              onChange={(e) => setSabotage((s) => ({ ...s, incumbentTies: e.target.checked }))}
            />{' '}
            ties go to the incumbent, not lowest ID
          </label>
          <label>
            radius ×{' '}
            <input
              type="range"
              min={0.5}
              max={1}
              step={0.05}
              value={sabotage.shrinkRadius ?? 1}
              onChange={(e) => setSabotage((s) => ({ ...s, shrinkRadius: Number(e.target.value) }))}
            />{' '}
            <span className="chip">{(sabotage.shrinkRadius ?? 1).toFixed(2)}</span>
          </label>
          <button className="btn danger" onClick={sabotageReplay} disabled={!!busy || !sabActive}>
            replay weakened
          </button>
        </div>
        <h3 style={{ marginTop: 18 }}>Deterministic failures — crafted cases from the test suite</h3>
        <p className="hint" style={{ marginTop: 0 }}>
          Real model data rarely trips a weakened rule (the certified radius is tight), so the contract
          tests ship adversarial fixtures that do. Each cell is the token a weakened rule returns; red means
          it differs from the dense FP32 reference.
        </p>
        <table className="t">
          <thead>
            <tr>
              <th>case</th>
              <th className="num">dense</th>
              <th className="num">honest</th>
              <th className="num">drop bound ties</th>
              <th className="num">trust seed score</th>
              <th className="num">incumbent ties</th>
              <th className="num">radius × 0.25</th>
            </tr>
          </thead>
          <tbody>
            {crafted.map((c) => (
              <tr key={c.name}>
                <td>{c.name}</td>
                <td className="num mono">{c.dense}</td>
                <td className={`num mono ${c.honest === c.dense ? 'hl-ok' : 'hl-bad'}`}>{c.honest}</td>
                <td className={`num mono ${c.dropTies === c.dense ? '' : 'hl-bad'}`}>{c.dropTies}</td>
                <td className={`num mono ${c.skipSeedRescore === c.dense ? '' : 'hl-bad'}`}>{c.skipSeedRescore}</td>
                <td className={`num mono ${c.incumbentTies === c.dense ? '' : 'hl-bad'}`}>{c.incumbentTies}</td>
                <td className={`num mono ${c.shrink === c.dense ? '' : 'hl-bad'}`}>{c.shrink}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  )
}
