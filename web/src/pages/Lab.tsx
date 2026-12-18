import { useEffect, useMemo, useRef, useState } from 'react'
import { useDemo } from '../lib/store.tsx'
import { fmtMb, fmtMs } from '../lib/fmt.ts'
import { headBytesRead } from '@core/model/generate.ts'
import type { ScreenResult } from '@core/certhead/index.ts'

interface LabView {
  pos: number
  screen: ScreenResult
  audited: ScreenResult
  z: Float32Array
  timeScreen: number
  timeDense: number
  shortlistToken: number
}

/** Rank rows by certified upper bound; survivors are a prefix of this list. */
function rankByUpper(view: LabView, head: { uppers: Float64Array; v: number }): number[] {
  const ids = Array.from({ length: head.v }, (_, i) => i)
  const u = head.uppers
  return ids.sort((a, b) => u[b]! - u[a]!)
}

export function Lab() {
  const { data } = useDemo()
  const [prompt, setPrompt] = useState(0)
  const [step, setStep] = useState(0)
  const [view, setView] = useState<LabView | null>(null)
  const [computing, setComputing] = useState(false)
  const [misses, setMisses] = useState<number[]>([])
  const cache = useRef(new Map<number, LabView>())

  const pos = data.fixtures.bounds[prompt]! + step
  const promptIds = useMemo(() => {
    const from = data.fixtures.bounds[prompt]!
    return data.fixtures.tokens.slice(from, from + data.fixtures.steps)
  }, [data, prompt])

  // static shortlist misses over all fixture positions (cheap: 32 dots each)
  useEffect(() => {
    const { head, shortlist, fixtures } = data
    const bad: number[] = []
    for (let p = 0; p < fixtures.tokens.length; p++) {
      const x = fixtures.vectors[p]!
      let best = shortlist[0]!
      let bestZ = head.dot(best, x)
      for (let k = 1; k < shortlist.length; k++) {
        const z = head.dot(shortlist[k]!, x)
        if (z > bestZ) {
          best = shortlist[k]!
          bestZ = z
        }
      }
      if (best !== fixtures.tokens[p]) bad.push(p)
    }
    setMisses(bad)
  }, [data])

  useEffect(() => {
    const hit = cache.current.get(pos)
    if (hit) {
      setView(hit)
      return
    }
    setComputing(true)
    const id = window.setTimeout(() => {
      const x = data.fixtures.vectors[pos]!
      const { head, shortlist } = data
      let t = performance.now()
      const screen = head.screen(x)
      const timeScreen = performance.now() - t
      t = performance.now()
      const z = head.denseScores(x)
      const timeDense = performance.now() - t
      const audited = head.screen(x, { audit: true })
      let sl = shortlist[0]!
      let slZ = z[sl]!
      for (const id2 of shortlist) {
        if (z[id2]! > slZ) {
          sl = id2
          slZ = z[id2]!
        }
      }
      const v: LabView = { pos, screen, audited, z, timeScreen, timeDense, shortlistToken: sl }
      if (cache.current.size > 64) cache.current.clear()
      cache.current.set(pos, v)
      setView(v)
      setComputing(false)
    }, 0)
    return () => window.clearTimeout(id)
  }, [data, pos])

  if (!view) {
    return (
      <p className="lead">
        <span className="spinner" /> analyzing position {pos}…
      </p>
    )
  }

  const { head, fixtures, tokenText, shortlist } = data
  const { screen, audited, z } = view
  let best = 0
  for (let i = 1; i < head.v; i++) if (z[i]! > z[best]!) best = i
  const refToken = fixtures.tokens[pos]!
  const survivorSet = new Set([screen.seed, ...screen.candidates])
  const ranked = rankByUpper(view, head)
  const shown = ranked.slice(0, Math.max(screen.candidates.length + 40, 320))
  const rows = screen.fallback
    ? [screen.seed]
    : ranked.filter((id) => survivorSet.has(id))
  const bytesDense = headBytesRead(head, 'dense', null, shortlist.length)
  const bytesCert = headBytesRead(head, 'cert', screen.rowsRefined, shortlist.length)
  const nextMiss = misses.find((m) => m > pos) ?? (misses.length > 0 ? misses[0]! : -1)

  const promptTokens: number[] = []
  {
    const from = fixtures.promptIdBounds?.[prompt] ?? 0
    const to = fixtures.promptIdBounds?.[prompt + 1] ?? from
    promptTokens.push(...(fixtures.promptIds?.slice(from, to) ?? []))
  }

  return (
    <div>
      <h1>Selection lab</h1>
      <p className="lead">
        One real hidden vector from the fixtures. The INT8 proxy scores every row and produces a certified
        interval <code>[center − radius, center + radius]</code>; only rows whose upper bound can still beat
        the winner's reference score are rescored at full FP32 precision.
      </p>

      <div className="ctl-row">
        <label>prompt</label>
        <select
          value={prompt}
          onChange={(e) => {
            setPrompt(Number(e.target.value))
            setStep(0)
          }}
        >
          {fixtures.prompts.map((p, i) => (
            <option key={i} value={i}>
              {i}: {p.length > 48 ? p.slice(0, 48) + '…' : p}
            </option>
          ))}
        </select>
        <label>step {step + 1}/{fixtures.steps}</label>
        <input
          type="range"
          min={0}
          max={fixtures.steps - 1}
          value={step}
          onChange={(e) => setStep(Number(e.target.value))}
        />
        <button
          className="btn"
          disabled={nextMiss < 0}
          onClick={() => {
            let p = nextMiss
            let i = prompt
            while (fixtures.bounds[i + 1]! <= p) i++
            while (i > 0 && fixtures.bounds[i]! > p) i--
            setPrompt(i)
            setStep(p - fixtures.bounds[i]!)
          }}
        >
          next shortlist miss ({misses.length} total)
        </button>
        {computing && <span className="chip accent"><span className="spinner" /> recomputing</span>}
      </div>

      {data.kind !== 'synthetic' && (
        <div className="card">
          <div className="token-stream">
            {promptTokens.map((t, i) => (
              <span key={`p${i}`} className="tok prompt" title={`id ${t}`}>
                {tokenText(t)}
              </span>
            ))}
            {promptIds.map((t, i) => (
              <span
                key={`g${i}`}
                className={`tok gen${i === step ? ' cur' : ''}`}
                title={`id ${t}`}
              >
                {tokenText(t)}
              </span>
            ))}
          </div>
        </div>
      )}

      <div className="card">
        <h3>Position {pos} — decision anatomy</h3>
        <div className="stat-grid">
          <div className="stat">
            <div className="k">rows rescored</div>
            <div className="v accent">
              {screen.rowsRefined.toLocaleString()} <span style={{ fontSize: 12, color: 'var(--muted)' }}>/ {head.v.toLocaleString()}</span>
            </div>
            <div className="sub">{(100 * screen.rowsRefined / head.v).toFixed(3)}% of the vocabulary</div>
          </div>
          <div className="stat">
            <div className="k">fallback</div>
            <div className={`v ${screen.fallback ? 'warn' : 'ok'}`}>{screen.fallback ? 'yes' : 'no'}</div>
            <div className="sub">threshold v/8 = {Math.floor(head.v / 8).toLocaleString()}</div>
          </div>
          <div className="stat">
            <div className="k">proxy seed correct?</div>
            <div className={`v ${screen.seed === best ? 'ok' : 'warn'}`}>{screen.seed === best ? 'yes' : 'rescued'}</div>
            <div className="sub">seed {screen.seed}, winner {best}</div>
          </div>
          <div className="stat">
            <div className="k">matches torch reference</div>
            <div className={`v ${screen.token === refToken ? 'ok' : 'bad'}`}>{screen.token === refToken ? 'yes' : 'NO'}</div>
            <div className="sub">token {refToken} · {JSON.stringify(tokenText(refToken))}</div>
          </div>
          <div className="stat">
            <div className="k">bound worst use</div>
            <div className="v">{(audited.audit!.maxRatio * 100).toFixed(1)}%</div>
            <div className="sub">of radius; {audited.audit!.violations === 0 ? '0 violations' : audited.audit!.violations + ' violations!'}</div>
          </div>
          <div className="stat">
            <div className="k">bytes touched</div>
            <div className="v">{fmtMb(bytesCert)}</div>
            <div className="sub">vs {fmtMb(bytesDense)} dense</div>
          </div>
          <div className="stat">
            <div className="k">screen time</div>
            <div className="v accent">{fmtMs(view.timeScreen)}</div>
            <div className="sub">measured in this browser</div>
          </div>
          <div className="stat">
            <div className="k">dense time</div>
            <div className="v">{fmtMs(view.timeDense)}</div>
            <div className="sub">reference pass, same browser</div>
          </div>
        </div>
      </div>

      <div className="card">
        <h3>The certified funnel</h3>
        <p className="hint" style={{ marginTop: 0 }}>
          Rows ranked by certified upper bound. Everything above the winner's reference score must be
          rescored — for real heads that is a handful of rows, then the bound plunges below the line.
          Green dots are true FP32 scores of the top rows: each stays inside its certified interval.
        </p>
        <FunnelCanvas
          ranked={shown}
          uppers={head.uppers}
          centers={head.centers}
          radii={head.radii}
          z={z}
          score={screen.seedScore}
          survivors={survivorSet}
          tokenText={tokenText}
        />
        <div className="legend">
          <span><span className="sw" style={{ background: 'var(--accent)' }} /> survivor (upper ≥ score)</span>
          <span><span className="sw" style={{ background: '#3a4a5e' }} /> discarded by the bound</span>
          <span><span className="sw" style={{ background: 'var(--ok)' }} /> true FP32 score</span>
          <span><span className="sw" style={{ background: 'var(--bad)' }} /> winner score line</span>
        </div>
      </div>

      <div className="grid2">
        <div className="card">
          <h3>Rescored rows {screen.fallback && <span className="chip warn">dense fallback</span>}</h3>
          {screen.fallback ? (
            <p className="hint" style={{ marginTop: 0 }}>
              More than v/8 rows survived the screen — the contract switches to the full dense scorer, so the
              decision is still exact.
            </p>
          ) : (
            <table className="t">
              <thead>
                <tr>
                  <th>row</th>
                  <th>token</th>
                  <th className="num">center</th>
                  <th className="num">±radius</th>
                  <th className="num">upper</th>
                  <th className="num">FP32 score</th>
                  <th className="num">bound used</th>
                </tr>
              </thead>
              <tbody>
                {rows.map((id) => {
                  const kept = id !== screen.seed
                  const used = Math.abs(z[id]! - head.centers[id]!) / head.radii[id]!
                  return (
                    <tr key={id} className={id === best ? 'hl-ok' : ''}>
                      <td className="mono">{id}{id === screen.seed ? ' ·seed' : ''}</td>
                      <td className="mono">{JSON.stringify(tokenText(id)).slice(0, 18)}</td>
                      <td className="num">{head.centers[id]!.toFixed(3)}</td>
                      <td className="num">{head.radii[id]!.toExponential(1)}</td>
                      <td className="num">{head.uppers[id]!.toFixed(3)}</td>
                      <td className="num">{z[id]!.toFixed(4)}</td>
                      <td className="num">{(100 * used).toFixed(1)}%</td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          )}
        </div>

        <div className="card">
          <h3>Static top-32 shortlist on the same vector</h3>
          {shortlist.includes(best) ? (
            <span className="chip ok">shortlist contains the winner this time</span>
          ) : (
            <span className="chip bad">
              shortlist loses token {best} · {JSON.stringify(tokenText(best)).slice(0, 24)}
            </span>
          )}
          <p className="hint">
            The shortlist was tuned to maximize its mean proxy score across all {fixtures.tokens.length}{' '}
            fixture positions — it still loses the correct winner on {misses.length} of{' '}
            {fixtures.tokens.length} positions. CertHead reads every row through the certified bound
            instead, so it cannot lose any row that could still win.
          </p>
          <div className="token-stream">
            {shortlist.map((id) => (
              <span key={id} className={`tok${id === best ? ' diff' : ''}`} title={`id ${id}`}>
                {tokenText(id)}
              </span>
            ))}
          </div>
        </div>
      </div>
    </div>
  )
}

interface FunnelProps {
  ranked: number[]
  uppers: Float64Array
  centers: Float64Array
  radii: Float64Array
  z: Float32Array
  score: number
  survivors: Set<number>
  tokenText: (id: number) => string
}

function FunnelCanvas(props: FunnelProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null)
  const [hover, setHover] = useState<{ x: number; y: number; id: number } | null>(null)

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    const parent = canvas.parentElement!
    const W = parent.clientWidth
    const H = 360
    const dpr = window.devicePixelRatio || 1
    canvas.width = W * dpr
    canvas.height = H * dpr
    canvas.style.width = `${W}px`
    canvas.style.height = `${H}px`
    const ctx = canvas.getContext('2d')!
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
    ctx.clearRect(0, 0, W, H)

    const { ranked, uppers, z, score, survivors } = props
    const n = ranked.length
    if (n === 0) return
    let yMax = -Infinity
    let yMin = Infinity
    for (let i = 0; i < n; i++) {
      const u = uppers[ranked[i]!]!
      if (u > yMax) yMax = u
      if (u < yMin) yMin = u
    }
    const zTop = Math.min(60, n)
    for (let i = 0; i < zTop; i++) {
      const v = z[ranked[i]!]!
      if (v > yMax) yMax = v
      if (v < yMin) yMin = v
    }
    yMax = Math.max(yMax, score) + (yMax - yMin) * 0.08
    yMin = Math.min(yMin, score) - (yMax - yMin) * 0.08
    const pad = { l: 56, r: 12, t: 10, b: 24 }
    const X = (i: number) => pad.l + ((W - pad.l - pad.r) * i) / Math.max(n - 1, 1)
    const Y = (v: number) => pad.t + (H - pad.t - pad.b) * (1 - (v - yMin) / (yMax - yMin))

    // grid + axis labels
    ctx.strokeStyle = '#1c2733'
    ctx.fillStyle = '#8b98a8'
    ctx.font = '11px ui-monospace, monospace'
    ctx.lineWidth = 1
    for (let g = 0; g <= 4; g++) {
      const v = yMin + ((yMax - yMin) * g) / 4
      const y = Y(v)
      ctx.beginPath()
      ctx.moveTo(pad.l, y)
      ctx.lineTo(W - pad.r, y)
      ctx.stroke()
      ctx.fillText(v.toFixed(2), 4, y + 4)
    }
    ctx.fillText(`top ${n} rows by upper bound →`, pad.l + 4, H - 6)

    // winner score line
    const sy = Y(score)
    ctx.strokeStyle = '#f87171'
    ctx.setLineDash([5, 4])
    ctx.beginPath()
    ctx.moveTo(pad.l, sy)
    ctx.lineTo(W - pad.r, sy)
    ctx.stroke()
    ctx.setLineDash([])
    ctx.fillStyle = '#f87171'
    ctx.fillText('winner score', W - pad.r - 76, sy - 5)

    // z dots (true scores of top rows)
    for (let i = 0; i < zTop; i++) {
      const id = ranked[i]!
      ctx.fillStyle = 'rgba(74,222,128,0.85)'
      ctx.beginPath()
      ctx.arc(X(i), Y(z[id]!), 1.6, 0, 2 * Math.PI)
      ctx.fill()
    }
    // upper dots
    for (let i = 0; i < n; i++) {
      const id = ranked[i]!
      const kept = survivors.has(id)
      ctx.fillStyle = kept ? 'rgba(92,200,255,0.95)' : 'rgba(58,74,94,0.55)'
      ctx.beginPath()
      ctx.arc(X(i), Y(uppers[id]!), kept ? 2.2 : 1.3, 0, 2 * Math.PI)
      ctx.fill()
    }
  })

  const onMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current
    if (!canvas) return
    const rect = canvas.getBoundingClientRect()
    const mx = e.clientX - rect.left
    const pad = { l: 56, r: 12 }
    const n = props.ranked.length
    if (n === 0) return
    const i = Math.round(((mx - pad.l) / (rect.width - pad.l - pad.r)) * (n - 1))
    const id = props.ranked[Math.max(0, Math.min(n - 1, i))]!
    setHover({ x: e.clientX - rect.left, y: e.clientY - rect.top, id })
  }

  return (
    <div className="canvas-frame" style={{ position: 'relative' }}>
      <canvas ref={canvasRef} onMouseMove={onMove} onMouseLeave={() => setHover(null)} />
      {hover && (
        <div
          style={{
            position: 'absolute',
            left: Math.min(hover.x + 12, 420),
            top: Math.max(hover.y - 64, 4),
            background: 'var(--panel-2)',
            border: '1px solid var(--line)',
            borderRadius: 6,
            padding: '6px 9px',
            fontSize: 11.5,
            fontFamily: 'var(--mono)',
            pointerEvents: 'none',
            whiteSpace: 'pre',
          }}
        >
          {`row ${hover.id}  ${JSON.stringify(props.tokenText(hover.id)).slice(0, 20)}\ncenter  ${props.centers[hover.id]!.toFixed(4)}\nradius  ${props.radii[hover.id]!.toExponential(2)}\nupper   ${props.uppers[hover.id]!.toFixed(4)}\nFP32    ${props.z[hover.id]!.toFixed(4)}\nused    ${(100 * Math.abs(props.z[hover.id]! - props.centers[hover.id]!) / props.radii[hover.id]!).toFixed(1)}% of radius`}
        </div>
      )}
    </div>
  )
}
