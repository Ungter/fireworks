// Numeric primitives for the frozen CertHead contract.
// FP32 rounding goes through Math.fround (round-to-nearest-even);
// FP64 work uses plain JS doubles, matching the C++ oracle's double
// arithmetic operation for operation.

export const f32 = Math.fround

/** Round to nearest integer, ties to even — C `nearbyint` under FE_TONEAREST. */
export function rne(v: number): number {
  const fl = Math.floor(v)
  const d = v - fl
  if (d > 0.5) return fl + 1
  if (d < 0.5) return fl
  return (fl & 1) === 0 ? fl : fl + 1
}

const fbuf = new Float32Array(1)
const ubuf = new Uint32Array(fbuf.buffer)

/** Bit pattern of an FP32 value. */
export function f32Bits(x: number): number {
  fbuf[0] = x
  return ubuf[0]!
}

/** FP32 value from a bit pattern. */
export function bitsToF32(bits: number): number {
  ubuf[0] = bits >>> 0
  return fbuf[0]!
}

/** BF16 bits -> FP32 value (exact: BF16 is the top half of FP32). */
export function bf16ToF32(h: number): number {
  ubuf[0] = (h & 0xffff) << 16
  return fbuf[0]!
}

/** FP16 bits -> FP32 value. Exact for every bit pattern, including subnormals. */
export function fp16ToF32(h: number): number {
  const s = (h & 0x8000) << 16
  const e = (h >> 10) & 0x1f
  const m = h & 0x3ff
  if (e === 0) return m === 0 ? (s ? -0 : 0) : (s ? -1 : 1) * m * 5.960464477539063e-8
  if (e === 31) {
    ubuf[0] = (s | 0x7f800000 | (m << 13)) >>> 0
    return fbuf[0]!
  }
  ubuf[0] = (s | ((e + 112) << 23) | (m << 13)) >>> 0
  return fbuf[0]!
}

/** FP32 -> FP16 bits, round-to-nearest-even (overflows to infinity at 65520). */
export function f32ToFp16(x: number): number {
  if (Number.isNaN(x)) return 0x7e00
  const sign = x < 0 || Object.is(x, -0) ? 0x8000 : 0
  const a = Math.abs(x)
  if (a === Infinity || a >= 65520) return sign | 0x7c00
  if (a < 2 ** -25) return sign
  if (a < 2 ** -14) return sign | rne(a * 2 ** 24)
  const bits = f32Bits(a)
  let e = ((bits >>> 23) & 0xff) - 127
  let m = bits & 0x7fffff
  const r = m & 0x1fff
  m >>>= 13
  if (r > 0x1000 || (r === 0x1000 && (m & 1) === 1)) m += 1
  if (m === 1024) {
    m = 0
    e += 1
  }
  if (e > 15) return sign | 0x7c00
  return sign | ((e + 15) << 10) | m
}

/** FP32 -> BF16 bits, round-to-nearest-even (NaN stays NaN). */
export function f32ToBf16(x: number): number {
  const bits = f32Bits(x)
  if ((bits & 0x7fffffff) > 0x7f800000) return ((bits >>> 16) | 0x40) & 0xffff
  return ((bits + 0x7fff + ((bits >>> 16) & 1)) >>> 16) & 0xffff
}
