import { CertHead, DomainError, type Sabotage, type ScreenResult } from '../certhead/index.ts'
import type { GptNeoxBody } from './gptneox.ts'

export type HeadMode = 'dense' | 'cert' | 'topk'

export interface GenerateOptions {
  mode: HeadMode
  steps: number
  audit?: boolean
  sabotage?: Partial<Sabotage>
  shortlistLen?: number
}

export interface StepStat {
  position: number
  token: number
  headMs: number
  bodyMs: number
  rowsRefined: number | null
  fallback: boolean | null
  mbRead: number
}

export interface GenResult {
  tokens: number[]
  stats: StepStat[]
  headMs: number
  bodyMs: number
  mbRead: number
  /** steps where the hidden vector fell outside the certified domain */
  unsupported: number[]
  screens: ScreenResult[]
}

/** Bytes the head step touches: packed originals (2B), or proxy+norms+rescores. */
export function headBytesRead(head: CertHead, mode: HeadMode, rowsRefined: number | null, shortlistLen: number): number {
  const { v, d } = head
  if (mode === 'dense') return v * d * 2
  if (mode === 'topk') return shortlistLen * d * 2
  return v * (1 + 32) + rowsRefined! * d * 2
}

export function generate(
  body: GptNeoxBody,
  head: CertHead,
  shortlist: number[],
  promptIds: number[],
  opts: GenerateOptions,
): GenResult {
  const shortlistLen = opts.shortlistLen ?? shortlist.length
  const sorted = [...shortlist].sort((a, b) => a - b)
  const stats: StepStat[] = []
  const screens: ScreenResult[] = []
  const unsupported: number[] = []
  const tokens: number[] = []
  let headMs = 0
  let bodyMs = 0
  let mbRead = 0
  body.reset()
  let h: Float64Array | null = null
  for (const id of promptIds) h = body.step(id)
  const hf = new Float32Array(head.d)
  for (let step = 0; step < opts.steps; step++) {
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
    let screen: ScreenResult | null = null
    if (opts.mode === 'cert') {
      try {
        screen = head.screen(hf, { audit: opts.audit, sabotage: opts.sabotage })
        token = screen.token
        rowsRefined = screen.rowsRefined
        fallback = screen.fallback
      } catch (err) {
        if (!(err instanceof DomainError)) throw err
        unsupported.push(step)
        token = head.dense(hf)
        rowsRefined = head.v
        fallback = true
      }
    } else if (opts.mode === 'dense') {
      token = head.dense(hf)
    } else {
      token = sorted[0]!
      let score = head.dot(token, hf)
      for (let i = 1; i < sorted.length; i++) {
        const z = head.dot(sorted[i]!, hf)
        if (z > score) {
          token = sorted[i]!
          score = z
        }
      }
    }
    const dt = performance.now() - t1
    headMs += dt
    const mb = headBytesRead(head, opts.mode, rowsRefined, shortlistLen)
    mbRead += mb
    stats.push({
      position: step,
      token,
      headMs: dt,
      bodyMs: step === 0 ? 0 : stats[step - 1] ? 0 : 0,
      rowsRefined,
      fallback,
      mbRead: mb,
    })
    if (screen) screens.push(screen)
    tokens.push(token)
  }
  return { tokens, stats, headMs, bodyMs, mbRead, unsupported, screens }
}

export interface ReplayRow {
  position: number
  ref: number
  dense: number
  cert: number
  seed: number
  survivors: number
  fallback: boolean
  seedWrong: boolean
}

export interface ReplayStats {
  positions: number
  certVsDense: number
  certVsReference: number
  seedErrors: number
  meanSurvivors: number
  maxSurvivors: number
  fallbacks: number
  maxRatio: number
  boundViolations: number
  rows: ReplayRow[]
}

/** Replay stored hidden vectors: certified screen vs dense vs torch reference. */
export function replayFixtures(
  head: CertHead,
  vectors: Float32Array[],
  refTokens: number[],
  opts: { audit?: boolean; sabotage?: Partial<Sabotage> } = {},
): ReplayStats {
  const rows: ReplayRow[] = []
  let certVsDense = 0
  let certVsReference = 0
  let seedErrors = 0
  let survivorsTotal = 0
  let maxSurvivors = 0
  let fallbacks = 0
  let maxRatio = 0
  let boundViolations = 0
  for (let i = 0; i < vectors.length; i++) {
    const x = vectors[i]!
    const dense = head.dense(x)
    const res = head.screen(x, { audit: opts.audit, sabotage: opts.sabotage })
    if (res.token !== dense) certVsDense++
    if (res.token !== refTokens[i]) certVsReference++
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
      ref: refTokens[i]!,
      dense,
      cert: res.token,
      seed: res.seed,
      survivors: res.rowsRefined,
      fallback: res.fallback,
      seedWrong: res.seed !== dense,
    })
  }
  return {
    positions: vectors.length,
    certVsDense,
    certVsReference,
    seedErrors,
    meanSurvivors: survivorsTotal / vectors.length,
    maxSurvivors,
    fallbacks,
    maxRatio,
    boundViolations,
    rows,
  }
}

/** Positions where a fixed shortlist loses the reference winner. */
export function shortlistMisses(
  head: CertHead,
  shortlist: number[],
  vectors: Float32Array[],
  refTokens: number[],
): { misses: number; positions: number[] } {
  const sorted = [...shortlist].sort((a, b) => a - b)
  const positions: number[] = []
  for (let i = 0; i < vectors.length; i++) {
    const x = vectors[i]!
    let best = sorted[0]!
    let score = head.dot(best, x)
    for (let k = 1; k < sorted.length; k++) {
      const z = head.dot(sorted[k]!, x)
      if (z > score) {
        best = sorted[k]!
        score = z
      }
    }
    if (best !== refTokens[i]) positions.push(i)
  }
  return { misses: positions.length, positions }
}
