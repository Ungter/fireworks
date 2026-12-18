import { f32, rne } from './math.ts'

/** Inflates every stored norm; absorbs sqrt rounding and norm inter-slop. */
export const SLACK = 1.0000000001
/** Absolute guard added to every radius (subnormal edges). */
export const TINY = 1e-19
/** Symmetric clamp for quantized activations. */
export const X_LIMIT = 16383
/** Largest supported hidden width. */
export const MAX_WIDTH = 1024
/** Domain of supported input components: |x| <= 2^20, nonzero |x| >= 2^-40. */
export const X_MAX = 2 ** 20
export const X_MIN_NONZERO = 2 ** -40

export class DomainError extends Error {
  constructor(message: string) {
    super(message)
    this.name = 'DomainError'
  }
}

/**
 * Per-vector quantization norms. `original` is the exact Euclidean norm of the
 * source vector, `approx` the norm of its quantized reconstruction, `error`
 * the norm of the residual — each inflated by SLACK. `scale` is the FP32
 * scale, so `scale * code` is exact in FP64 for every supported code.
 */
export interface Norms {
  scale: number
  original: number
  approx: number
  error: number
}

/**
 * Quantize x[off .. off+d) to `limit`-clamped integer codes (round to nearest,
 * ties to even) and return the norms. Throws DomainError on inputs outside the
 * supported range. Port of `quantize` in experiments/certhead.cpp, same
 * operation order and double accumulation.
 */
export function quantizeInto(
  x: Float32Array,
  off: number,
  d: number,
  limit: number,
  q: Int8Array | Int16Array,
  qoff: number,
): Norms {
  let peak = 0
  for (let i = 0; i < d; i++) {
    const a = Math.abs(x[off + i]!)
    if (!(a <= X_MAX) || (a !== 0 && a < X_MIN_NONZERO)) throw new DomainError('outside experiment range')
    if (a > peak) peak = a
  }
  // A binary32 scale times any supported integer code fits exactly in binary64.
  const scale = peak ? f32(peak / limit) : 1.0
  let orig = 0
  let approx = 0
  let err = 0
  for (let i = 0; i < d; i++) {
    let code = rne(x[off + i]! / scale)
    if (code > limit) code = limit
    else if (code < -limit) code = -limit
    q[qoff + i] = code
    const a = scale * code
    const r = x[off + i]! - a
    const v = x[off + i]!
    orig += v * v
    approx += a * a
    err += r * r
  }
  return {
    scale,
    original: Math.sqrt(orig) * SLACK,
    approx: Math.sqrt(approx) * SLACK,
    error: Math.sqrt(err) * SLACK,
  }
}
