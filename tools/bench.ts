/**
 * Paired-sweep benchmark of the TS head, mirroring experiments/certhead.py
 * timed_pair: alternating dense and screened sweeps over the stored fixture
 * vectors, median ms per decision, byte accounting, survivor statistics.
 *
 *   npm run bench            # pythia
 *   npm run bench -- smollm2 # smollm2 replay set
 */
import { readFileSync } from 'node:fs'
import { loadArtifact, type ArtifactIo } from '../src/model/artifact.ts'
import { headBytesRead } from '../src/model/generate.ts'

const ROOT = 'web/public/artifacts'
const fsIo: ArtifactIo = {
  json: (u) => Promise.resolve(JSON.parse(readFileSync(`${ROOT}${u.slice('/artifacts'.length)}`, 'utf8'))),
  bytes: (u) => {
    const b = readFileSync(`${ROOT}${u.slice('/artifacts'.length)}`)
    return Promise.resolve(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) as ArrayBuffer)
  },
}

function median(xs: number[]): number {
  const s = [...xs].sort((a, b) => a - b)
  const m = s.length >> 1
  return s.length % 2 ? s[m]! : (s[m - 1]! + s[m]!) / 2
}

async function main() {
  const slug = process.argv[2] === 'smollm2' ? 'smollm2' : 'pythia'
  const art = await loadArtifact(`/artifacts/${slug}`, fsIo)
  const { head, fixtureVectors: vecs, fixtureTokens } = art
  console.log(`\n${slug}: ${art.meta.model} · head ${head.v}x${head.d} ${art.meta.packing} · ${vecs.length} fixture vectors`)

  // correctness first
  for (let i = 0; i < vecs.length; i++) {
    const token = head.screen(vecs[i]!).token
    if (token !== fixtureTokens[i]) throw new Error(`mismatch at position ${i}: ${token} vs ${fixtureTokens[i]}`)
  }
  console.log('screened == torch reference on all fixture positions')

  const rounds = 3
  const denseMs: number[] = []
  const screenMs: number[] = []
  for (let r = 0; r < rounds; r++) {
    for (const mode of r % 2 === 0 ? ['dense', 'screen'] : ['screen', 'dense']) {
      const t0 = performance.now()
      if (mode === 'dense') for (const x of vecs) head.dense(x)
      else for (const x of vecs) head.screen(x)
      const ms = (performance.now() - t0) / vecs.length
      ;(mode === 'dense' ? denseMs : screenMs).push(ms)
    }
  }
  const d = median(denseMs)
  const s = median(screenMs)

  let survivors = 0
  let maxSurvivors = 0
  let fallbacks = 0
  for (const x of vecs) {
    const res = head.screen(x)
    survivors += res.rowsRefined
    if (res.rowsRefined > maxSurvivors) maxSurvivors = res.rowsRefined
    if (res.fallback) fallbacks++
  }
  const meanSurvivors = survivors / vecs.length

  // audit a subset for the bound worst use
  let maxRatio = 0
  const audited = Math.min(8, vecs.length)
  for (let i = 0; i < audited; i++) {
    const res = head.screen(vecs[i]!, { audit: true })
    if (res.audit!.violations > 0) throw new Error('bound violation!')
    if (res.audit!.maxRatio > maxRatio) maxRatio = res.audit!.maxRatio
  }

  const denseBytes = headBytesRead(head, 'dense', null, 0)
  const certBytes = headBytesRead(head, 'cert', meanSurvivors, 0)
  const out = {
    model: art.meta.model,
    v: head.v,
    d: head.d,
    packing: art.meta.packing,
    positions: vecs.length,
    dense_ms_per_token: +d.toFixed(3),
    screen_ms_per_token: +s.toFixed(3),
    head_speedup: +(d / s).toFixed(3),
    mean_rows_rescored: +meanSurvivors.toFixed(2),
    max_rows_rescored: maxSurvivors,
    fallbacks,
    audited_positions: audited,
    max_bound_fraction: +maxRatio.toFixed(4),
    bytes_dense_per_decision: denseBytes,
    bytes_cert_per_decision: Math.round(certBytes),
    bytes_ratio: +(denseBytes / certBytes).toFixed(2),
    extra_memory_bytes: head.v * (head.d + 32),
  }
  console.log(JSON.stringify(out, null, 2))
}

await main()
