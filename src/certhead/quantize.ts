import { f32, rne } from './math.ts'

/** Inflates every stored norm; absorbs sqrt rounding and norm inter-slop. */
export const SLACK = 1.0000000001
/** Absolute guard added to every radius (subnormal edges). */
export const TINY = 1e-19
/** Symmetric clamp for quantized activations. */
export const X_LIMIT = 16383
/** Largest supported hidden width (contract v2: LFM3-1.7B has d = 2048). */
export const MAX_WIDTH = 2048
/** Domain of supported input components: |x| <= 2^20, nonzero |x| >= 2^-40. */
export const X_MAX = 2 ** 20
export const X_MIN_NONZERO = 2 ** -40

/** Symmetric weight-code limit for a proxy bit width (INT4, INT6, INT8). */
export function weightLimit(bits: number): number {
  if (bits !== 4 && bits !== 6 && bits !== 8) throw new DomainError('bits must be 4, 6 or 8')
  return 2 ** (bits - 1) - 1
}

/**
 * The proxy integer dot stays inside signed INT32 when d * limit * X_LIMIT < 2^31:
 * INT6 (limit 31) allows d = 2048 (2048 * 31 * 16383 = 1,040,123,904), INT8
 * (limit 127) only d = 1024 (2,130,576,384). Contract v2.
 */
export function proxyFitsInt32(d: number, limit: number): boolean {
  return d * limit * X_LIMIT < 2 ** 31
}

/**
 * Pack signed 6-bit codes (-32..31) four per three bytes, little-endian bit
 * order. `n` must be a multiple of 4 (d % 32 == 0 in the contract).
 */
export function packInt6(codes: Int8Array, off: number, n: number, out: Uint8Array, outOff = 0): void {
  if (n % 4 !== 0) throw new DomainError('INT6 packing needs a multiple of 4 codes')
  for (let i = 0; i < n; i += 4) {
    const c0 = codes[off + i]! & 63
    const c1 = codes[off + i + 1]! & 63
    const c2 = codes[off + i + 2]! & 63
    const c3 = codes[off + i + 3]! & 63
    const v = c0 | (c1 << 6) | (c2 << 12) | (c3 << 18)
    const o = outOff + (i >> 2) * 3
    out[o] = v & 0xff
    out[o + 1] = (v >>> 8) & 0xff
    out[o + 2] = (v >>> 16) & 0xff
  }
}

/** Unpack INT6 codes produced by packInt6 (sign-extended). */
export function unpackInt6(bytes: Uint8Array, off: number, n: number, out: Int8Array, outOff = 0): void {
  if (n % 4 !== 0) throw new DomainError('INT6 unpacking needs a multiple of 4 codes')
  const sext = (x: number) => (x >= 32 ? x - 64 : x)
  for (let i = 0; i < n; i += 4) {
    const o = off + (i >> 2) * 3
    const v = bytes[o]! | (bytes[o + 1]! << 8) | (bytes[o + 2]! << 16)
    out[outOff + i] = sext(v & 63)
    out[outOff + i + 1] = sext((v >>> 6) & 63)
    out[outOff + i + 2] = sext((v >>> 12) & 63)
    out[outOff + i + 3] = sext((v >>> 18) & 63)
  }
}

/** Bytes of a packed INT6 proxy over v*d codes. */
export function int6Bytes(v: number, d: number): number {
  return ((v * d) * 3) / 4
}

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
