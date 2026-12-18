import { useState } from 'react'
import { useDemo, useSmollm2 } from '../lib/store.tsx'
import { runChunked } from '../lib/async.ts'
import { replayFixtures, shortlistMisses } from '@core/model/generate.ts'
import type { Sabotage } from '@core/certhead/index.ts'
import results from '../../../experiments/certhead-results.json'
import type { DemoData } from '../lib/store.tsx'

function ExperimentRow({ model }: { model: string }) {
  const exp = (results.experiments as { model: string }[]).find((e) => e.model === model)
  if (!exp) return null
  const w8 = (exp as { w8?: { seed_errors: number; mean_survivors: number; max_fraction: number; fallback: number } }).w8
  if (!w8) return null
  return (
    <div className="stat">
      <div className="k">C++ experiment (w8)</div>
      <div className="v" style={{ fontSize: 14 }}>
        seed errors {w8.seed_errors} · mean rescored {w8.mean_survivors} · worst bound {(100 * w8.max_fraction).toFixed(1)}%
      </div>
      <div className="sub">single CPU thread, from experiments/certhead-results.json</div>
    </div>
  )
}

export function Replay() {
  const { data: pythia } = useDemo()
  const smol = useSmollm2()
  const [source, setSource] = useState<'pythia' | 'smollm2'>('pythia')
  const [audit, setAudit] = useState(false)
  const [sabotage, setSabotage] = useState<Partial<Sabotage>>({})
  const [stats, setStats] = useState<Awaited<ReturnType<typeof replayFixtures>> | null>(null)
  const [misses, setMisses] = useState<number[]>([])
  const [busy, setBusy] = useState(false)
  const [progress, setProgress] = useState(0)

  const data: DemoData | null = source === 'pythia' ? pythia : smol.data

  const run = async () => {
    if (!data) return
    setBusy(true)
    setStats(null)
    setProgress(0)
    const { head, fixtures } = data
    const n = fixtures.tokens.length
    const rows: ReturnType<typeof replayFixtures>['rows'] = []
    let certVsDense = 0
    let certVsReference = 0
    let seedErrors = 0
    let survivorsTotal = 0
    let maxSurvivors = 0
    let fallbacks = 0
    let maxRatio = 0
    let boundViolations = 0
    await runChunked(
      n,
      audit ? 2 : 8,
      (i) => {
        const res = head.screen(fixtures.vectors[i]!, { audit, sabotage })
        const dense = head.dense(fixtures.vectors[i]!)
        if (res.token !== dense) certVsDense++
        if (res.token !== fixtures.tokens[i]) certVsReference++
        if (res.seed !== dense) seedErrors++
        survivorsTotal += res.rowsRefined
        if (res.rowsRefined > maxSurvivors) maxSurvivors = res.rowsRefined
        if (res.fallback) fallbacks++
        if (res.audit) {
          if (res.audit.violations > 0) boundViolations++
          if (res.audit.maxRatio > maxRatio) maxRatio = res.audit.maxRatio
        }
        rows.push({
          position: i,
          ref: fixtures.tokens[i]!,
          dense,
          cert: res.token,
          seed: res.seed,
          survivors: res.rowsRefined,
          fallback: res.fallback,
          seedWrong: res.seed !== dense,
        })
      },
      (done) => setProgress(done / n),
    )
    const miss = shortlistMisses(head, data.shortlist, fixtures.vectors, fixtures.tokens)
    setMisses(miss.positions)
    setStats({
      positions: n,
      certVsDense,
      certVsReference,
      seedErrors,
      meanSurvivors: survivorsTotal / n,
      maxSurvivors,
      fallbacks,
      maxRatio,
      boundViolations,
      rows,
    })
    setBusy(false)
  }

  return (
    <div>
      <h1>Replay</h1>
      <p className="lead">
        Re-run the certified decision on stored hidden vectors from real decoding sessions and compare with
        the torch reference tokens: the screen must equal the dense scorer everywhere, even where the INT8
        seed guess was wrong.
      </p>

      <div className="ctl-row">
        <label>head</label>
        <select value={source} onChange={(e) => { setSource(e.target.value as 'pythia' | 'smollm2'); setStats(null) }}>
          <option value="pythia">pythia-14m (loaded)</option>
          <option value="smollm2">SmolLM2-135M (replay set, ~87 MB)</option>
        </select>
        <label>
          <input type="checkbox" checked={audit} onChange={(e) => setAudit(e.target.checked)} /> verify every
          row bound (slow)
        </label>
        <label>
          <input
            type="checkbox"
            checked={sabotage.incumbentTies === true}
            onChange={(e) => setSabotage((s) => ({ ...s, incumbentTies: e.target.checked }))}
          />{' '}
          sabotage: incumbent ties
        </label>
        <button className="btn primary" onClick={run} disabled={busy || !data}>
          {busy ? <><span className="spinner" /> replaying…</> : 'replay all positions'}
        </button>
        {busy && <span className="chip accent">{(progress * 100).toFixed(0)}%</span>}
      </div>

      {busy && (
        <div className="progress">
          <div style={{ width: `${progress * 100}%` }} />
        </div>
      )}

      {source === 'smollm2' && !smol.data && (
        <div className="card">
          <h3>SmolLM2-135M replay set</h3>
          <p className="hint" style={{ marginTop: 0 }}>
            The SmolLM2 head is 49152×576 (28.3M weights) — the demo ships it as an optional download
            (~87 MB: BF16 rows, INT8 proxy, certified norms, 384 hidden vectors with reference tokens from
            the same 16 prompts). Generate it with <code>python tools/extract.py --model smollm2</code>,
            then load it here.
          </p>
          <div className="ctl-row">
            <button className="btn" onClick={() => void smol.load()} disabled={smol.loading}>
              {smol.loading ? <><span className="spinner" /> downloading…</> : 'load SmolLM2 head'}
            </button>
            {smol.error && <span className="chip bad">{smol.error.slice(0, 80)}</span>}
          </div>
        </div>
      )}

      {stats && data && (
        <>
          <div className="card">
            <h3>{data.label}</h3>
            <div className="stat-grid">
              <div className="stat">
                <div className="k">screen ≠ dense</div>
                <div className={`v ${stats.certVsDense === 0 ? 'ok' : 'bad'}`}>{stats.certVsDense}</div>
                <div className="sub">the guarantee, {stats.positions} positions</div>
              </div>
              <div className="stat">
                <div className="k">≠ torch reference</div>
                <div className={`v ${stats.certVsReference === 0 ? 'ok' : 'warn'}`}>{stats.certVsReference}</div>
                <div className="sub">scoring-order edge cases would show here</div>
              </div>
              <div className="stat">
                <div className="k">INT8 seed wrong</div>
                <div className="v warn">{stats.seedErrors}</div>
                <div className="sub">rescued by the exact rescoring</div>
              </div>
              <div className="stat">
                <div className="k">mean rows rescored</div>
                <div className="v accent">{stats.meanSurvivors.toFixed(2)}</div>
                <div className="sub">max {stats.maxSurvivors} · {stats.fallbacks} fallbacks</div>
              </div>
              {audit && (
                <div className="stat">
                  <div className="k">bound violations</div>
                  <div className={`v ${stats.boundViolations === 0 ? 'ok' : 'bad'}`}>{stats.boundViolations}</div>
                  <div className="sub">worst use {(100 * stats.maxRatio).toFixed(1)}% of radius</div>
                </div>
              )}
              <div className="stat">
                <div className="k">static top-32 misses</div>
                <div className="v bad">{misses.length}</div>
                <div className="sub">of {stats.positions} reference winners</div>
              </div>
              <ExperimentRow model={source === 'pythia' ? 'EleutherAI/pythia-14m' : 'HuggingFaceTB/SmolLM2-135M'} />
            </div>
          </div>

          <div className="grid2">
            <div className="card">
              <h3>Per-position decisions</h3>
              <table className="t">
                <thead>
                  <tr>
                    <th>pos</th>
                    <th>prompt</th>
                    <th className="num">ref</th>
                    <th className="num">cert</th>
                    <th className="num">seed</th>
                    <th className="num">rescored</th>
                  </tr>
                </thead>
                <tbody>
                  {stats.rows.slice(0, 40).map((r) => (
                    <tr key={r.position} className={r.cert !== r.ref ? 'hl-bad' : r.seedWrong ? 'hl-ok' : ''}>
                      <td className="mono">{r.position}</td>
                      <td className="mono">
                        {promptAt(data, r.position).slice(0, 26)}
                      </td>
                      <td className="num mono">{data.tokenText(r.ref).trim().slice(0, 12) || r.ref}</td>
                      <td className="num mono">{r.cert === r.ref ? '=' : data.tokenText(r.cert).trim().slice(0, 12)}</td>
                      <td className="num mono">{r.seedWrong ? '✗' : '='}</td>
                      <td className="num mono">{r.survivors}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              {stats.rows.length > 40 && <p className="hint">showing first 40 of {stats.rows.length}</p>}
            </div>

            <div className="card">
              <h3>Reference continuations (torch decode)</h3>
              {data.fixtures.prompts.map((p, i) => {
                const from = data.fixtures.bounds[i]!
                const to = data.fixtures.bounds[i + 1]!
                return (
                  <div key={i} style={{ marginBottom: 10 }}>
                    <div className="token-stream">
                      <span className="tok prompt">{p.length > 40 ? p.slice(0, 40) + '…' : p}</span>
                      {data.fixtures.tokens.slice(from, to).map((t, k) => (
                        <span key={k} className="tok gen">
                          {data.tokenText(t)}
                        </span>
                      ))}
                    </div>
                  </div>
                )
              })}
            </div>
          </div>
        </>
      )}
    </div>
  )
}

function promptAt(data: DemoData, pos: number): string {
  const b = data.fixtures.bounds
  for (let i = 0; i + 1 < b.length; i++) {
    if (pos >= b[i]! && pos < b[i + 1]!) return data.fixtures.prompts[i] ?? ''
  }
  return ''
}
