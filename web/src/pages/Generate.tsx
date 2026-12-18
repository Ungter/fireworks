import { useState } from 'react'
import { useDemo } from '../lib/store.tsx'
import { runChunked } from '../lib/async.ts'
import { fmtMb, fmtMs } from '../lib/fmt.ts'
import { headBytesRead, type HeadMode, type StepStat } from '@core/model/generate.ts'
import { DomainError } from '@core/certhead/index.ts'

interface ModeResult {
  mode: HeadMode
  tokens: number[]
  stats: StepStat[]
  headMs: number
  bodyMs: number
  mbRead: number
  unsupported: number[]
}

const MODES: { id: HeadMode; label: string; blurb: string }[] = [
  { id: 'dense', label: 'Dense FP32', blurb: 'the contract scorer reads every packed row' },
  { id: 'cert', label: 'CertHead', blurb: 'INT8 screen + certified rescoring' },
  { id: 'topk', label: 'Top-32 shortlist', blurb: 'fixed shortlist, no guarantee' },
]

export function Generate() {
  const { data } = useDemo()
  const [text, setText] = useState(data.fixtures.prompts[0] ?? '')
  const [steps, setSteps] = useState(24)
  const [results, setResults] = useState<Partial<Record<HeadMode, ModeResult>>>({})
  const [progress, setProgress] = useState<string | null>(null)
  const [running, setRunning] = useState(false)

  if (data.kind !== 'pythia' || !data.body || !data.tokenizer) {
    return (
      <div>
        <h1>Generate</h1>
        <p className="lead">End-to-end greedy generation runs the real pythia-14m transformer in your browser.</p>
        <div className="note warn">
          <b>No model artifact loaded.</b> The demo is running on a synthetic head. Run{' '}
          <code>python tools/extract.py</code> once and reload to generate real text with all three head
          modes. The Replay tab still works on synthetic fixtures.
        </div>
      </div>
    )
  }

  const runAll = async () => {
    setRunning(true)
    setResults({})
    const head = data.head
    const body = data.body!
    const tokenizer = data.tokenizer!
    const shortlist = data.shortlist
    const promptIds = tokenizer.encode(text)
    const sortedShortlist = [...shortlist].sort((a, b) => a - b)
    for (const { id: mode } of MODES) {
      body.reset()
      let h: Float64Array | null = null
      for (const pid of promptIds) h = body.step(pid)
      const hf = new Float32Array(head.d)
      const tokens: number[] = []
      const stats: StepStat[] = []
      const unsupported: number[] = []
      let headMs = 0
      let bodyMs = 0
      let mbRead = 0
      await runChunked(
        steps,
        1,
        (step) => {
          if (step > 0) {
            const t0 = performance.now()
            h = body.step(tokens[step - 1]!)
            bodyMs += performance.now() - t0
          }
          for (let i = 0; i < head.d; i++) hf[i] = h![i]!
          const t1 = performance.now()
          let token: number
          let rowsRefined: number | null = null
          let fallback: boolean | null = null
          if (mode === 'cert') {
            try {
              const res = head.screen(hf)
              token = res.token
              rowsRefined = res.rowsRefined
              fallback = res.fallback
            } catch (err) {
              if (!(err instanceof DomainError)) throw err
              unsupported.push(step)
              token = head.dense(hf)
              rowsRefined = head.v
              fallback = true
            }
          } else if (mode === 'dense') {
            token = head.dense(hf)
          } else {
            token = sortedShortlist[0]!
            let score = head.dot(token, hf)
            for (let k = 1; k < sortedShortlist.length; k++) {
              const zid = head.dot(sortedShortlist[k]!, hf)
              if (zid > score) {
                token = sortedShortlist[k]!
                score = zid
              }
            }
          }
          const dt = performance.now() - t1
          headMs += dt
          const mb = headBytesRead(head, mode, rowsRefined, shortlist.length)
          mbRead += mb
          tokens.push(token)
          stats.push({ position: step, token, headMs: dt, bodyMs: 0, rowsRefined, fallback, mbRead: mb })
        },
        (done, total) => setProgress(`${mode}: step ${done}/${total}`),
      )
      setResults((r) => ({ ...r, [mode]: { mode, tokens, stats, headMs, bodyMs, mbRead, unsupported } }))
    }
    setProgress(null)
    setRunning(false)
  }

  const dense = results.dense
  const promptIds = data.tokenizer.encode(text)

  return (
    <div>
      <h1>Generate</h1>
      <p className="lead">
        The full loop in your browser: a TS port of the pythia-14m body (float64 math, FP16-packed weights)
        feeding three interchangeable heads. CertHead and the dense scorer must agree on every token;
        the shortlist will not.
      </p>

      <div className="card">
        <div className="ctl-row">
          <label>prompt preset</label>
          <select
            onChange={(e) => setText(data.fixtures.prompts[Number(e.target.value)] ?? '')}
            value={data.fixtures.prompts.indexOf(text) >= 0 ? String(data.fixtures.prompts.indexOf(text)) : ''}
          >
            <option value="">— custom —</option>
            {data.fixtures.prompts.map((p, i) => (
              <option key={i} value={i}>
                {i}: {p.length > 44 ? p.slice(0, 44) + '…' : p}
              </option>
            ))}
          </select>
          <label>steps</label>
          <input type="range" min={4} max={48} value={steps} onChange={(e) => setSteps(Number(e.target.value))} />
          <span className="chip">{steps}</span>
          <button className="btn primary" onClick={runAll} disabled={running}>
            {running ? <><span className="spinner" /> running…</> : 'run all three heads'}
          </button>
          {progress && <span className="chip accent">{progress}</span>}
        </div>
        <textarea value={text} onChange={(e) => setText(e.target.value)} spellCheck={false} />
        <p className="hint">
          {promptIds.length} prompt tokens · ids [{promptIds.slice(0, 12).join(', ')}
          {promptIds.length > 12 ? ', …' : ''}]
        </p>
      </div>

      <div className="grid3">
        {MODES.map(({ id, label, blurb }) => {
          const r = results[id]
          const mismatch = (i: number) => dense && r && dense.tokens[i] !== r.tokens[i]
          return (
            <div className="card" key={id}>
              <h3>
                {label} {r && id !== 'dense' && (
                  <span className={`chip ${diffCount(dense, r) === 0 ? 'ok' : 'bad'}`}>
                    {diffCount(dense, r) === 0 ? 'agrees with dense' : `${diffCount(dense, r)} tokens differ`}
                  </span>
                )}
              </h3>
              <p className="hint" style={{ marginTop: 0 }}>{blurb}</p>
              {!r ? (
                <p className="hint">not run yet</p>
              ) : (
                <>
                  <div className="stat-grid" style={{ marginBottom: 10 }}>
                    <div className="stat">
                      <div className="k">head</div>
                      <div className="v accent">{fmtMs(r.headMs / r.tokens.length)}</div>
                      <div className="sub">per token</div>
                    </div>
                    <div className="stat">
                      <div className="k">body</div>
                      <div className="v">{fmtMs(r.bodyMs / Math.max(r.tokens.length - 1, 1))}</div>
                      <div className="sub">per token</div>
                    </div>
                    <div className="stat">
                      <div className="k">bytes / decision</div>
                      <div className="v">{fmtMb(r.mbRead / r.tokens.length)}</div>
                      <div className="sub">
                        {id === 'cert'
                          ? `mean rescored ${(meanRefined(r.stats)).toFixed(1)} rows`
                          : id === 'topk'
                            ? '32 rows exactly'
                            : `${data.head.v.toLocaleString()} rows`}
                      </div>
                    </div>
                    {r.unsupported.length > 0 && (
                      <div className="stat">
                        <div className="k">unsupported inputs</div>
                        <div className="v warn">{r.unsupported.length}</div>
                        <div className="sub">fell back to dense</div>
                      </div>
                    )}
                  </div>
                  <div className="token-stream">
                    {promptIds.map((t, i) => (
                      <span key={`p${i}`} className="tok prompt">{data.tokenizer!.decode([t])}</span>
                    ))}
                    {r.tokens.map((t, i) => (
                      <span key={`g${i}`} className={`tok gen${mismatch(i) ? ' diff' : ''}`} title={`id ${t}`}>
                        {data.tokenizer!.decode([t])}
                      </span>
                    ))}
                  </div>
                </>
              )}
            </div>
          )
        })}
      </div>

      {dense && results.cert && (
        <div className="card">
          <h3>Verdict</h3>
          {diffCount(dense, results.cert) === 0 ? (
            <div className="note">
              <b>CertHead agreed with the dense FP32 scorer on all {dense.tokens.length} generated tokens</b>
              {results.cert!.unsupported.length === 0
                ? ', with no dense fallbacks and no inputs outside the certified domain.'
                : `, with ${results.cert!.unsupported.length} inputs outside the certified domain handled by dense fallback.`}
              {' '}The top-32 shortlist diverged on {diffCount(dense, results.topk)} of them.
            </div>
          ) : (
            <div className="note warn">
              <b>Mismatch!</b> CertHead produced {diffCount(dense, results.cert)} differing tokens — this
              would be a contract violation; please report it.
            </div>
          )}
        </div>
      )}
    </div>
  )
}

function diffCount(a?: ModeResult, b?: ModeResult): number {
  if (!a || !b) return 0
  let n = 0
  for (let i = 0; i < a.tokens.length; i++) if (a.tokens[i] !== b.tokens[i]) n++
  return n
}

function meanRefined(stats: StepStat[]): number {
  if (stats.length === 0) return 0
  let s = 0
  for (const st of stats) s += st.rowsRefined ?? 0
  return s / stats.length
}
