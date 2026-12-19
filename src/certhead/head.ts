import { denseDot } from './dense.ts'
import { f32Bits, f32ToFp16, fp16ToF32 } from './math.ts'
import { DomainError, MAX_WIDTH, SLACK, TINY, X_LIMIT, packInt6, proxyFitsInt32, quantizeInto, weightLimit, type Norms } from './quantize.ts'

export { DomainError }

/** Reduction-error factor for a width-d FP32 FMA tree with d/32 + 5 roundings. */
export function gammaFor(d: number): number {
  const gu = (d / 32 + 5) * 2 ** -24
  return gu / (1 - gu)
}

/**
 * Deliberate weakenings of the certified rule, for the failure demo.
 * The honest implementation uses shrinkRadius=1, dropTies=false,
 * skipSeedRescore=false.
 */
export interface Sabotage {
  /** multiply every certified radius by this factor (< 1 breaks the bound) */
  shrinkRadius: number
  /** discard a competitor whose upper bound merely TIES the winner score */
  dropTies: boolean
  /** trust the proxy seed score instead of rescaling it exactly */
  skipSeedRescore: boolean
  /** let rescored ties keep the incumbent instead of the lowest token ID */
  incumbentTies: boolean
}

export const HONEST: Sabotage = { shrinkRadius: 1, dropTies: false, skipSeedRescore: false, incumbentTies: false }

export interface ScreenOptions {
  /** verify center-radius <= reference <= center+radius for every row */
  audit?: boolean
  sabotage?: Partial<Sabotage>
}

export interface AuditStats {
  /** rows where the certified bound failed to cover the reference score */
  violations: number
  /** max |reference - center| / radius over all rows */
  maxRatio: number
}

export interface ScreenResult {
  token: number
  /** argmax of the proxy centers (lowest ID on ties) */
  seed: number
  /** FP32 reference score of the seed (or its proxy center under sabotage) */
  seedScore: number
  /** rows whose upper bound kept them alive, excluding the seed, ascending */
  candidates: number[]
  /** more than 1/8 of the vocabulary survived: full dense pass was run */
  fallback: boolean
  /** reference dot products computed for this decision */
  rowsRefined: number
  /** ids rescored at full precision and their reference scores (fallback: seed only) */
  refinedIds: number[]
  refinedScores: number[]
  audit: AuditStats | null
}

/** A certified greedy head: packed original rows + INT8 proxy + per-row norms. */
export class CertHead {
  readonly v: number
  readonly d: number
  readonly bf16: boolean
  /** proxy code width: 4, 6 or 8 bits (symmetric limit 7, 31 or 127) */
  readonly bits: number
  /** symmetric weight-code limit for this proxy */
  readonly limit: number
  readonly gamma: number
  /** packed original weights, row-major, v*d uint16 (FP16 or BF16 bits) */
  readonly w: Uint16Array
  /** proxy codes, row-major, v*d (values in [-limit, limit]) */
  readonly q: Int8Array
  /** flat per-row norms, v*4 doubles: scale, original, approx, error */
  readonly norms: Float64Array
  /** per-row proxy centers from the last screen() */
  readonly centers: Float64Array
  /** per-row certified radii from the last screen() */
  readonly radii: Float64Array
  /** per-row upper bounds from the last screen() */
  readonly uppers: Float64Array
  private readonly h: Int16Array

  private constructor(v: number, d: number, bf16: boolean, bits: number, w: Uint16Array, q: Int8Array, norms: Float64Array) {
    if (v <= 0 || d <= 0 || d > MAX_WIDTH || d % 32 !== 0 || v > Math.floor(2147483647 / d)) {
      throw new DomainError('unsupported head shape')
    }
    const limit = weightLimit(bits)
    if (!proxyFitsInt32(d, limit)) throw new DomainError('proxy integer dot can overflow INT32 at this width and bit width')
    if (w.length !== v * d || q.length !== v * d || norms.length !== v * 4) {
      throw new DomainError('packed buffer length mismatch')
    }
    this.v = v
    this.d = d
    this.bf16 = bf16
    this.bits = bits
    this.limit = limit
    this.gamma = gammaFor(d)
    this.w = w
    this.q = q
    this.norms = norms
    this.centers = new Float64Array(v)
    this.radii = new Float64Array(v)
    this.uppers = new Float64Array(v)
    this.h = new Int16Array(d)
  }

  /**
   * Build from row-major FP32 weights (like create_head in certhead.cpp).
   * Rows must be exactly representable in the packed dtype — checked, not
   * rounded. The INT4/INT6/INT8 proxy and its norms are derived here.
   */
  static fromFloat32(src: Float32Array, v: number, d: number, bf16: boolean, bits: 4 | 6 | 8): CertHead {
    const limit = weightLimit(bits)
    if (src.length !== v * d) throw new DomainError('source length mismatch')
    const w = new Uint16Array(v * d)
    const q = new Int8Array(v * d)
    const norms = new Float64Array(v * 4)
    const head = new CertHead(v, d, bf16, bits, w, q, norms)
    for (let i = 0; i < v; i++) {
      const row = i * d
      const n = quantizeInto(src, row, d, limit, q, row)
      norms[4 * i] = n.scale
      norms[4 * i + 1] = n.original
      norms[4 * i + 2] = n.approx
      norms[4 * i + 3] = n.error
      for (let j = row; j < row + d; j++) {
        const value = src[j]!
        if (bf16) {
          const u = f32Bits(value)
          if (u & 0xffff) throw new DomainError('not BF16')
          w[j] = u >>> 16
        } else {
          const h = f32ToFp16(value)
          if (fp16ToF32(h) !== value) throw new DomainError('not FP16')
          w[j] = h
        }
      }
    }
    return head
  }

  /** Build from pre-packed artifacts (loader path; norms as flat doubles). */
  static fromPacked(v: number, d: number, bf16: boolean, w: Uint16Array, q: Int8Array, norms: Float64Array, bits: 4 | 6 | 8 = 8): CertHead {
    return new CertHead(v, d, bf16, bits, w, q, norms)
  }

  /** Packed INT6 proxy bytes (4 codes per 3 bytes); only for a 6-bit proxy. */
  packedInt6(): Uint8Array {
    if (this.bits !== 6) throw new DomainError('not an INT6 proxy')
    const out = new Uint8Array((this.v * this.d * 3) / 4)
    for (let i = 0; i < this.v; i++) packInt6(this.q, i * this.d, this.d, out, (i * this.d * 3) / 4)
    return out
  }

  rowNorm(i: number): Norms {
    return {
      scale: this.norms[4 * i]!,
      original: this.norms[4 * i + 1]!,
      approx: this.norms[4 * i + 2]!,
      error: this.norms[4 * i + 3]!,
    }
  }

  /** Reference FP32 score of one row (the contract reduction). */
  dot(i: number, x: Float32Array): number {
    return denseDot(this.w, i * this.d, x, this.d, this.bf16)
  }

  /** Reference scores of every row (one full dense pass). */
  denseScores(x: Float32Array): Float32Array {
    const out = new Float32Array(this.v)
    for (let i = 0; i < this.v; i++) out[i] = this.dot(i, x)
    return out
  }

  /** Dense argmax over the reference scores, lowest ID on ties. */
  dense(x: Float32Array): number {
    let best = 0
    let score = this.dot(0, x)
    for (let i = 1; i < this.v; i++) {
      const z = this.dot(i, x)
      if (z > score) {
        best = i
        score = z
      }
    }
    return best
  }

  /** EXACT integer proxy dot: |sum| < 2^31 in the supported domain. */
  private proxyDot(qoff: number): number {
    const { q, h, d } = this
    let s = 0
    for (let j = 0; j < d; j++) s += q[qoff + j]! * h[j]!
    return s
  }

  /**
   * Certified screening decision. Port of `screen` in certhead.cpp:
   *
   *   1. quantize x to INT16 codes with per-vector scale and residual norms
   *   2. every row: proxy center + certified radius; keep the argmax center as seed
   *   3. rescore the seed exactly; keep every row with upper >= seed score (ties kept)
   *   4. rescore survivors exactly; strictly-better wins, equal scores go to the
   *      lowest ID; if more than 1/8 of the vocabulary survived, dense fallback
   *
   * With audit: true the certified interval is checked against the reference
   * score of every row (violations counted, not thrown).
   */
  screen(x: Float32Array, opts: ScreenOptions = {}): ScreenResult {
    if (x.length !== this.d) throw new DomainError('input length mismatch')
    const { v, d, centers, radii, uppers } = this
    const sabotage = { ...HONEST, ...(opts.sabotage ?? {}) }
    const a = quantizeInto(x, 0, d, X_LIMIT, this.h, 0)
    const audit = opts.audit === true
    let violations = 0
    let maxRatio = 0
    let seed = 0
    let high = -Infinity
    for (let i = 0; i < v; i++) {
      const bScale = this.norms[4 * i]!
      const bOriginal = this.norms[4 * i + 1]!
      const bError = this.norms[4 * i + 3]!
      const bApprox = this.norms[4 * i + 2]!
      const center = this.proxyDot(i * d) * (a.scale * bScale)
      // Reference FMA error + W residual + activation residual + FP64 guard.
      let radius =
        ((this.gamma * bOriginal + bError) * a.original + bApprox * a.error + Math.abs(center) * 1e-12) * SLACK + TINY
      if (sabotage.shrinkRadius !== 1) radius *= sabotage.shrinkRadius
      centers[i] = center
      radii[i] = radius
      // Round the upper up: fl64(c + r) can sit an ulp below the exact c + r, and a
      // dropped near-tie would change the certified decision. The explicit
      // 2^-49-relative margin (plus an absolute denormal floor) keeps the stored
      // upper above centre + radius (upper_ge in proof/math/src/Upp.antt).
      {
        const sum = center + radius
        uppers[i] = sum + (Math.abs(center) + Math.abs(radius)) * 2 ** -49 + 2 ** -1070
      }
      if (center > high) {
        seed = i
        high = center
      }
      if (audit) {
        const z = this.dot(i, x)
        if (!(center - radius <= z && z <= uppers[i]!)) violations++
        const ratio = Math.abs(z - center) / radius
        if (ratio > maxRatio) maxRatio = ratio
      }
    }
    const seedScore = sabotage.skipSeedRescore ? high : this.dot(seed, x)
    const keep = sabotage.dropTies
      ? (upper: number) => upper > seedScore
      : (upper: number) => upper >= seedScore
    const candidates: number[] = []
    for (let i = 0; i < v; i++) if (i !== seed && keep(uppers[i]!)) candidates.push(i)
    const fallback = candidates.length + 1 > Math.floor(v / 8)
    const auditStats = audit ? { violations, maxRatio } : null
    if (fallback) {
      return {
        token: this.dense(x),
        seed,
        seedScore,
        candidates,
        fallback: true,
        rowsRefined: v + 1,
        refinedIds: [seed],
        refinedScores: [seedScore],
        audit: auditStats,
      }
    }
    let best = seed
    let score = seedScore
    const refinedIds = [seed]
    const refinedScores = [seedScore]
    for (const i of candidates) {
      const z = this.dot(i, x)
      refinedIds.push(i)
      refinedScores.push(z)
      if (z > score || (!sabotage.incumbentTies && z === score && i < best)) {
        best = i
        score = z
      }
    }
    return {
      token: best,
      seed,
      seedScore,
      candidates,
      fallback: false,
      rowsRefined: refinedIds.length,
      refinedIds,
      refinedScores,
      audit: auditStats,
    }
  }

  /** Dense or screened decision, like choose() in certhead.cpp. */
  choose(x: Float32Array, screen = true, opts: ScreenOptions = {}): number {
    return screen ? this.screen(x, opts).token : this.dense(x)
  }
}
