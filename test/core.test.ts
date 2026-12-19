import test from 'node:test'
import assert from 'node:assert/strict'
import {
  CertHead,
  DomainError,
  bf16ToF32,
  denseDot,
  f32ToBf16,
  f32ToFp16,
  fp16ToF32,
  packInt6,
  rne,
  unpackInt6,
} from '../src/certhead/index.ts'

function mulberry32(seed: number): () => number {
  let a = seed >>> 0
  return () => {
    a = (a + 0x6d2b79f5) | 0
    let t = Math.imul(a ^ (a >>> 15), 1 | a)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

function gauss(rand: () => number): number {
  const u = Math.max(rand(), 1e-12)
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rand())
}

function randn(rand: () => number, n: number): Float32Array {
  const out = new Float32Array(n)
  for (let i = 0; i < n; i++) out[i] = gauss(rand)
  return out
}

/** Round to a packed dtype, like torch .to(dtype).float() in test_head. */
function roundTo(x: Float32Array, bf16: boolean): Float32Array {
  const out = new Float32Array(x.length)
  for (let i = 0; i < x.length; i++) {
    out[i] = bf16 ? bf16ToF32(f32ToBf16(x[i]!)) : fp16ToF32(f32ToFp16(x[i]!))
  }
  return out
}

test('rounding primitives', () => {
  assert.equal(rne(0.5), 0)
  assert.equal(rne(1.5), 2)
  assert.equal(rne(2.5), 2)
  assert.equal(rne(3.5), 4)
  assert.equal(rne(-0.5), 0)
  assert.equal(rne(-1.5), -2)
  assert.equal(rne(0.49999999999999994), 0)
  assert.equal(f32ToFp16(1), 0x3c00)
  assert.equal(f32ToFp16(-2), 0xc000)
  assert.equal(f32ToFp16(65504), 0x7bff)
  assert.equal(f32ToFp16(65520), 0x7c00)
  assert.equal(fp16ToF32(0x0001), 2 ** -24)
  assert.equal(fp16ToF32(0x7bff), 65504)
  assert.equal(fp16ToF32(0xfc00), -Infinity)
  assert.ok(Number.isNaN(fp16ToF32(0x7e00)))
  for (const h of [0x0000, 0x8000, 0x0001, 0x03ff, 0x0400, 0x3c00, 0xbc00, 0x7bff, 0xc000, 0x7c00, 0xfc00]) {
    assert.equal(f32ToFp16(fp16ToF32(h)), h)
  }
  for (const v of [0, 1, -1, 0.5, 3.25, -1000, 2 ** -40]) {
    assert.equal(bf16ToF32(f32ToBf16(v)), v)
  }
})

test('denseDot: contract reduction on hand-checkable values', () => {
  // [1, 2, 0...] . [3, 4, 0...] = 11, exact in both packed formats
  for (const bf of [false, true]) {
    const w = new Uint16Array(64)
    const set = (i: number, v: number) => {
      w[i] = bf ? f32ToBf16(v) : f32ToFp16(v)
    }
    set(0, 1)
    set(1, 2)
    const x = new Float32Array(64)
    x[0] = 3
    x[1] = 4
    assert.equal(denseDot(w, 0, x, 64, bf), 11)
  }
})

test('fixtures from test_head (certhead.py)', () => {
  const rand = mulberry32(62)
  for (const bf of [false, true]) {
    for (const bits of [4, 8] as const) {
      const w = roundTo(randn(rand, 128 * 128), bf)
      for (let j = 0; j < 128; j++) {
        w[j] = 1
        w[128 + j] = 1
      }
      const head = CertHead.fromFloat32(w, 128, 128, bf, bits)
      const vectors: Float32Array[] = [new Float32Array(128), new Float32Array(128).fill(1)]
      for (let k = 0; k < 64; k++) vectors.push(randn(rand, 128))
      for (const x of vectors) {
        const res = head.screen(x, { audit: true })
        assert.equal(res.audit!.violations, 0)
        assert.equal(res.token, head.dense(x))
      }
      const ones = new Float32Array(128).fill(1)
      const r1 = head.screen(ones, { audit: true })
      assert.equal(r1.token, 0)
      assert.equal(r1.rowsRefined, 2)
      const zeros = new Float32Array(128)
      const r0 = head.screen(zeros, { audit: true })
      assert.equal(r0.token, 0)
      assert.equal(r0.fallback, true)
      for (const bad of [NaN, Infinity, 2 ** 21, 2 ** -41]) {
        const x = new Float32Array(128).fill(bad)
        assert.throws(() => head.screen(x), DomainError)
      }
    }
  }
})

test('32 misleading candidates below the proxy winner (test_head fixture)', () => {
  const w = new Float32Array(512 * 128)
  for (let i = 1; i <= 32; i++) {
    w[i * 128] = 0.5
    w[i * 128 + 1] = 1
  }
  const x = new Float32Array(128)
  x[0] = 1
  for (const value of [0.5, 0.50390625]) {
    w[0] = value
    const head = CertHead.fromFloat32(w, 512, 128, true, 8)
    const res = head.screen(x, { audit: true })
    assert.equal(res.token, 0)
    assert.equal(head.dense(x), 0)
    assert.equal(res.seed, 1)
    assert.equal(res.rowsRefined, 33)
    assert.equal(res.fallback, false)
    assert.equal(res.audit!.violations, 0)
  }
})

test('max width, products at the signed-code extremes', () => {
  const w = new Float32Array(16 * 1024).fill(1)
  w.fill(-1, 1024, 2048)
  const head = CertHead.fromFloat32(w, 16, 1024, true, 8)
  const x = new Float32Array(1024).fill(-1)
  const res = head.screen(x, { audit: true })
  assert.equal(res.token, 1)
  assert.equal(head.dense(x), 1)
  assert.equal(res.audit!.violations, 0)
})

test('random heads and vectors: screened decision always equals dense', () => {
  const rand = mulberry32(2026)
  for (const bf of [false, true]) {
    for (const bits of [8, 4] as const) {
      for (const [v, d] of [[256, 64], [1024, 32], [128, 128]] as const) {
        const w = roundTo(randn(rand, v * d), bf)
        const head = CertHead.fromFloat32(w, v, d, bf, bits)
        for (let k = 0; k < 24; k++) {
          const x = randn(rand, d)
          const res = head.screen(x, { audit: true })
          assert.equal(res.audit!.violations, 0)
          assert.equal(res.token, head.dense(x))
        }
      }
    }
  }
})

test('contract v2: INT6 packing roundtrip, width 2048, INT32 proxy bound', () => {
  // INT6 pack/unpack: every signed code in [-32, 31]
  const n = 64
  const codes = new Int8Array(n)
  for (let i = 0; i < n; i++) codes[i] = ((i * 7) % 64) - 32
  const bytes = new Uint8Array((n * 3) / 4)
  packInt6(codes, 0, n, bytes, 0)
  const back = new Int8Array(n)
  unpackInt6(bytes, 0, n, back, 0)
  assert.deepEqual(Array.from(back), Array.from(codes))
  assert.throws(() => packInt6(new Int8Array(6), 0, 6, new Uint8Array(5)), DomainError)

  // width 2048: INT6 proxy is admitted, INT8 proxy would overflow INT32 and is rejected
  const v = 8
  const d = 2048
  const rand = mulberry32(2048)
  const w = roundTo(randn(rand, v * d), true)
  for (let j = 0; j < d; j++) {
    w[j] = 1
    w[d + j] = -1
  }
  const head6 = CertHead.fromFloat32(w, v, d, true, 6)
  assert.equal(head6.bits, 6)
  assert.equal(head6.limit, 31)
  assert.equal(head6.packedInt6().length, (v * d * 3) / 4)
  for (let k = 0; k < 6; k++) {
    const x = randn(rand, d)
    const res = head6.screen(x, { audit: true })
    assert.equal(res.audit!.violations, 0)
    assert.equal(res.token, head6.dense(x))
  }
  assert.throws(() => CertHead.fromFloat32(w, v, d, true, 8), DomainError)
  // INT8 still works at width 1024
  const w8 = new Float32Array(v * 1024).fill(1)
  assert.doesNotThrow(() => CertHead.fromFloat32(w8, v, 1024, true, 8))
  // width above 2048 is out of the contract
  assert.throws(() => CertHead.fromFloat32(new Float32Array(v * 2080), v, 2080, true, 6), DomainError)
  // denseDot at width 2048: the 64-block reduction still sums exactly for powers of two
  const ww = new Uint16Array(d)
  const xx = new Float32Array(d)
  for (let j = 0; j < d; j++) {
    ww[j] = f32ToBf16(1)
    xx[j] = 1
  }
  assert.equal(denseDot(ww, 0, xx, d, true), 2048)
})

test('stored upper dominates centre + radius by at least the proved margin', () => {
  // upper_ge (proof/math/src/Upp.antt): the code's margin (|c|+|r|)*2^-49 + 2^-1070
  // dominates (|c|+|r|)*2^-50 + 2^-1071. Check the code formula on adversarial values
  // (cancellation, huge, tiny, zero) by reading the stored uppers from a real screen.
  const rand = mulberry32(4242)
  const d = 2048
  const v = 4
  const w = roundTo(randn(rand, v * d), true)
  for (let j = 0; j < d; j++) w[j] = 1
  const head = CertHead.fromFloat32(w, v, d, true, 6)
  const xs = [
    randn(rand, d),
    new Float32Array(d).fill(0),
    new Float32Array(d).fill(2 ** 20),
    new Float32Array(d).map((_, i) => (i % 2 === 0 ? 1 : -1) * 2 ** -40),
  ]
  for (const x of xs) {
    head.screen(x)
    for (let i = 0; i < v; i++) {
      const c = head.centers[i]!
      const r = head.radii[i]!
      const sum = c + r
      const u = head.uppers[i]!
      const proved = (Math.abs(c) + Math.abs(r)) * 2 ** -50 + 2 ** -1071
      assert.ok(u >= sum, `upper below the exact sum at row ${i}`)
      assert.ok(u - sum >= proved * 0.999, `margin below the proved lower bound at row ${i}`)
    }
  }
})

test('packing exactness is enforced, not rounded', () => {
  const w = new Float32Array(32 * 32).fill(1)
  w[0] = 1 + 2 ** -23 // FP32-representable, not BF16-exact
  assert.throws(() => CertHead.fromFloat32(w, 32, 32, true, 8), DomainError)
  w[0] = 1 + 2 ** -15 // FP32-representable, not FP16-exact
  assert.throws(() => CertHead.fromFloat32(w, 32, 32, false, 8), DomainError)
})

test('sabotage: weakened tie rules lose the lowest-ID winner', () => {
  // test_head fixture: exact tie at 0.5 between row 0 and rows 1..32;
  // the proxy seed is row 1, the certified winner is row 0.
  const w = new Float32Array(512 * 128)
  for (let i = 1; i <= 32; i++) {
    w[i * 128] = 0.5
    w[i * 128 + 1] = 1
  }
  w[0] = 0.5
  const x = new Float32Array(128)
  x[0] = 1
  const head = CertHead.fromFloat32(w, 512, 128, true, 8)
  assert.equal(head.choose(x, true), 0)
  // ties resolved for the incumbent instead of the lowest ID
  assert.equal(head.screen(x, { sabotage: { incumbentTies: true } }).token, 1)
  // trusting the proxy seed score discards the true winner's bound
  assert.equal(head.screen(x, { sabotage: { skipSeedRescore: true } }).token, 1)
})

test('adversarial: residual aligned with x defeats a shrunk radius', () => {
  // 16-row FP16 head, d=32, x = e0. Row W carries a large second component
  // (-127/16) so its per-row scale is exactly 2^-4, then a first component of
  // 245/64 = 61.25 scales -> code 61 with residual 2^-6 aligned with x.
  // The seed row S scores 489/128, below W's true score but above W's center.
  // The honest radius covers the residual; a quarter radius does not.
  const v = 16
  const d = 32
  const W = 2
  const S = 9
  const w = new Float32Array(v * d)
  w[W * d] = 245 / 64
  w[W * d + 1] = -127 / 16
  w[S * d] = 489 / 128
  const x = new Float32Array(d)
  x[0] = 1
  const head = CertHead.fromFloat32(w, v, d, false, 8)
  const honest = head.screen(x, { audit: true })
  assert.equal(honest.audit!.violations, 0)
  assert.equal(honest.token, W)
  assert.equal(honest.seed, S)
  assert.equal(honest.fallback, false)
  const shrunk = head.screen(x, { sabotage: { shrinkRadius: 0.25 } })
  assert.equal(shrunk.token, S)
  const audited = head.screen(x, { audit: true, sabotage: { shrinkRadius: 0.25 } })
  assert.ok(audited.audit!.violations > 0)
})
