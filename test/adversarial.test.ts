import test from 'node:test'
import assert from 'node:assert/strict'
import {
  CertHead,
  DomainError,
  HONEST,
  X_LIMIT,
  X_MAX,
  X_MIN_NONZERO,
  bf16ToF32,
  bitsToF32,
  denseDot,
  f32,
  f32Bits,
  f32ToBf16,
  f32ToFp16,
  fp16ToF32,
  quantizeInto,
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

/** Round to a packed dtype, dropping values that leave the supported domain. */
function roundTo(x: Float32Array, bf16: boolean): Float32Array {
  const out = new Float32Array(x.length)
  for (let i = 0; i < x.length; i++) {
    let r = bf16 ? bf16ToF32(f32ToBf16(x[i]!)) : fp16ToF32(f32ToFp16(x[i]!))
    if (!Number.isFinite(r) || Math.abs(r) > X_MAX || (r !== 0 && Math.abs(r) < X_MIN_NONZERO)) r = 0
    out[i] = r
  }
  return out
}

/** Keep a vector inside the supported input domain. */
function sanitizeVec(x: Float32Array): Float32Array {
  for (let i = 0; i < x.length; i++) {
    const v = x[i]!
    if (!Number.isFinite(v)) {
      x[i] = 0
      continue
    }
    const a = Math.abs(v)
    if (a > X_MAX) x[i] = (v < 0 ? -1 : 1) * X_MAX
    else if (a !== 0 && a < X_MIN_NONZERO) x[i] = (v < 0 ? -1 : 1) * X_MIN_NONZERO
  }
  return x
}

/** Independent transcription of dense_dot in experiments/certhead.cpp. */
function oracleDot(w: Uint16Array, off: number, x: Float32Array, d: number, bf16: boolean): number {
  const a = new Float64Array(8)
  const b = new Float64Array(8)
  const c = new Float64Array(8)
  const e = new Float64Array(8)
  const dec = bf16 ? bf16ToF32 : fp16ToF32
  for (let j = 0; j < d; j += 32) {
    for (let l = 0; l < 8; l++) {
      a[l] = f32(a[l]! + dec(w[off + j + l]!) * x[j + l]!)
      b[l] = f32(b[l]! + dec(w[off + j + 8 + l]!) * x[j + 8 + l]!)
      c[l] = f32(c[l]! + dec(w[off + j + 16 + l]!) * x[j + 16 + l]!)
      e[l] = f32(e[l]! + dec(w[off + j + 24 + l]!) * x[j + 24 + l]!)
    }
  }
  const s = new Float64Array(8)
  for (let l = 0; l < 8; l++) s[l] = f32(f32(a[l]! + b[l]!) + f32(c[l]! + e[l]!))
  const y0 = f32(s[0]! + s[4]!)
  const y1 = f32(s[1]! + s[5]!)
  const y2 = f32(s[2]! + s[6]!)
  const y3 = f32(s[3]! + s[7]!)
  return f32(f32(y0 + y2) + f32(y1 + y3))
}

function rowResiduals(head: CertHead, row: number): Float64Array {
  const d = head.d
  const scale = head.rowNorm(row).scale
  const out = new Float64Array(d)
  const dec = head.bf16 ? bf16ToF32 : fp16ToF32
  for (let j = 0; j < d; j++) {
    out[j] = dec(head.w[row * d + j]!) - scale * head.q[row * d + j]!
  }
  return out
}

// Values chosen to hit domain edges, dyadic rounding boundaries and ties.
const X_PAL: number[] = [
  0,
  -0,
  2 ** -40,
  -(2 ** -40),
  2 ** -39,
  2 ** -30,
  2 ** -24,
  2 ** -14,
  2 ** -10,
  0.5,
  -0.5,
  1,
  -1,
  2,
  -2,
  3,
  0.49609375,
  126.5,
  127,
  -127,
  65504,
  -65504,
  X_MAX,
  -(X_MAX - 2 ** -3),
  16383 * 2 ** -14,
  -(16383 * 2 ** -14),
  126.5 * 2 ** -8,
  -(126.5 * 2 ** -8),
  1 + 2 ** -23,
  1 - 2 ** -24,
]

const W_PAL: number[] = [
  0,
  2 ** -40,
  -(2 ** -40),
  2 ** -14,
  -(2 ** -14),
  2 ** -10,
  0.5,
  -0.5,
  1,
  -1,
  126.5 * 2 ** -8,
  -126.5 * 2 ** -8,
  127 * 2 ** -8,
  65504,
  -65504,
  X_MAX,
  -X_MAX,
]

function makeWeights(rand: () => number, v: number, d: number, bf: boolean, mode: number): Float32Array {
  const w = new Float32Array(v * d)
  if (mode === 0) {
    for (let i = 0; i < v * d; i++) w[i] = gauss(rand)
    return roundTo(w, bf)
  }
  if (mode === 1) {
    for (let i = 0; i < v * d; i++) w[i] = W_PAL[Math.floor(rand() * W_PAL.length)]!
    return roundTo(w, bf)
  }
  if (mode === 2) {
    const mags = [2 ** -8, 2 ** -4, 0.5, 1, 8, 100]
    for (let i = 0; i < v; i++) {
      const mag = mags[Math.floor(rand() * mags.length)]!
      for (let j = 0; j < d; j++) w[i * d + j] = rand() < 0.5 ? mag : -mag
    }
    for (let k = 0; k < Math.min(3, v); k++) {
      const a = Math.floor(rand() * v)
      const b = Math.floor(rand() * v)
      w.copyWithin(b * d, a * d, a * d + d)
    }
    return roundTo(w, bf)
  }
  const lim = 127
  const s = 2 ** -8
  for (let i = 0; i < v; i++) {
    const pattern = Math.floor(rand() * 4)
    if (pattern === 0) {
      const k = Math.floor(rand() * d)
      for (let j = 0; j < d; j++) w[i * d + j] = (lim - 0.5) * s * (rand() < 0.5 ? 1 : -1)
      w[i * d + k] = lim * s * (rand() < 0.5 ? 1 : -1)
    } else if (pattern === 1) {
      for (let t = 0; t < 3; t++) {
        const k = Math.floor(rand() * d)
        w[i * d + k] = lim * s * (rand() < 0.5 ? 1 : -1)
      }
    } else if (pattern === 2) {
      for (let j = 0; j < d; j++) {
        const p = Math.floor(rand() * 6) - 3
        w[i * d + j] = 2 ** p * (rand() < 0.5 ? 1 : -1)
      }
    } else {
      w[i * d] = 0.5
      if (d > 1) w[i * d + 1] = 1
      for (let j = 2; j < d; j++) if (rand() < 0.1) w[i * d + j] = rand() < 0.5 ? 0.5 : 1
    }
  }
  return roundTo(w, bf)
}

function makeVector(rand: () => number, head: CertHead, kind: number): Float32Array {
  const d = head.d
  const x = new Float32Array(d)
  if (kind === 0) {
    for (let j = 0; j < d; j++) x[j] = X_PAL[Math.floor(rand() * X_PAL.length)]!
  } else if (kind === 1) {
    for (let j = 0; j < d; j++) x[j] = gauss(rand)
  } else if (kind === 2) {
    const mags = [2 ** -40, 2 ** -30, 2 ** -14, 2 ** -8, 0.5, 1, 8, 1024, X_MAX - 2 ** -3]
    const mag = mags[Math.floor(rand() * mags.length)]!
    for (let j = 0; j < d; j++) x[j] = rand() < 0.5 ? mag : -mag
  } else if (kind === 3) {
    const row = Math.floor(rand() * head.v)
    const r = rowResiduals(head, row)
    let peak = 0
    for (let j = 0; j < d; j++) peak = Math.max(peak, Math.abs(r[j]!))
    if (peak > 0) {
      const targets = [2 ** -10, 1, 2 ** 10, 65504, X_MAX]
      const gain = targets[Math.floor(rand() * targets.length)]! / peak
      for (let j = 0; j < d; j++) x[j] = r[j]! * gain
    } else {
      for (let j = 0; j < d; j++) x[j] = gauss(rand)
    }
  } else if (kind === 4) {
    const k = Math.floor(rand() * d)
    const vals = [16383 * 2 ** -14, 1, 0.5, 2 ** -40, X_MAX]
    x[k] = vals[Math.floor(rand() * vals.length)]!
    if (rand() < 0.5) x[Math.floor(rand() * d)] = -x[k]!
  } else {
    const bases = [1, 0.5, 2 ** -40, 2 ** -14, X_MAX]
    const base = bases[Math.floor(rand() * bases.length)]!
    for (let j = 0; j < d; j++) {
      const k = Math.floor(rand() * 5) - 2
      x[j] = bitsToF32((f32Bits(base) + k) >>> 0) * (rand() < 0.5 ? 1 : -1)
    }
  }
  return sanitizeVec(x)
}

function checkInvariants(head: CertHead, x: Float32Array, res: ReturnType<CertHead['screen']>): void {
  assert.equal(res.audit!.violations, 0)
  assert.ok(res.audit!.maxRatio <= 1, `ratio ${res.audit!.maxRatio} exceeded 1`)
  assert.equal(res.token, head.dense(x))
  assert.equal(res.fallback, res.candidates.length + 1 > Math.floor(head.v / 8))
  const inCandidates = new Set(res.candidates)
  let prev = -1
  for (const c of res.candidates) {
    assert.ok(c > prev, 'candidates must be ascending')
    prev = c
    assert.notEqual(c, res.seed)
    assert.ok(head.uppers[c]! >= res.seedScore)
  }
  for (let i = 0; i < head.v; i++) {
    // the stored upper is centre + radius rounded UP by an explicit margin
    const sum = head.centers[i]! + head.radii[i]!
    const margin = (Math.abs(head.centers[i]!) + Math.abs(head.radii[i]!)) * 2 ** -49 + 2 ** -1070
    assert.ok(head.uppers[i]! >= sum, `upper below centre + radius at row ${i}`)
    assert.ok(head.uppers[i]! <= sum + margin * 1.000001, `upper margin too large at row ${i}`)
    assert.ok(head.radii[i]! > 0)
    if (i !== res.seed && !inCandidates.has(i)) {
      assert.ok(head.uppers[i]! < res.seedScore, `row ${i} should have been discarded`)
    }
  }
  assert.equal(res.refinedIds[0], res.seed)
  if (res.fallback) {
    assert.deepEqual(res.refinedIds, [res.seed])
    assert.equal(res.rowsRefined, head.v + 1)
  } else {
    assert.deepEqual(res.refinedIds, [res.seed, ...res.candidates])
    assert.equal(res.refinedScores.length, res.refinedIds.length)
    assert.equal(res.rowsRefined, res.refinedIds.length)
    for (let k = 0; k < res.refinedIds.length; k++) {
      assert.equal(res.refinedScores[k], head.dot(res.refinedIds[k]!, x))
    }
  }
}

test('packing round-trips over every 16-bit pattern', () => {
  for (let h = 0; h < 65536; h++) {
    const v = fp16ToF32(h)
    if (!Number.isNaN(v)) assert.equal(f32ToFp16(v), h, `fp16 ${h.toString(16)}`)
    const b = bf16ToF32(h)
    if (!Number.isNaN(b)) assert.equal(f32ToBf16(b), h, `bf16 ${h.toString(16)}`)
  }
  assert.ok(Number.isNaN(fp16ToF32(0x7e00)))
  assert.ok(Number.isNaN(fp16ToF32(0xfe01)))
  assert.ok(Number.isNaN(bf16ToF32(0x7fc0)))
  assert.equal(fp16ToF32(0x8000), -0)
  assert.ok(Object.is(fp16ToF32(0x8000), -0))
  assert.equal(f32ToFp16(65504), 0x7bff)
  assert.equal(f32ToFp16(65519.996), 0x7bff)
  assert.equal(f32ToFp16(65520), 0x7c00)
})

test('denseDot matches an independent model of the C++ reduction', () => {
  const rand = mulberry32(0xd3e5e)
  for (const bf of [false, true]) {
    for (const d of [32, 64, 96, 128, 576]) {
      const w = new Float32Array(d)
      for (let j = 0; j < d; j++) w[j] = gauss(rand)
      const head = CertHead.fromFloat32(roundTo(w, bf), 1, d, bf, 8)
      for (let k = 0; k < 20; k++) {
        const x = sanitizeVec(randn(rand, d))
        if (k === 0) x.fill(2 ** -40)
        if (k === 1) x.fill(X_MAX)
        if (k === 2) x.fill(-0)
        if (k === 3) x.fill(2 ** -40).fill(X_MAX, 0, 1)
        assert.equal(denseDot(head.w, 0, x, d, bf), oracleDot(head.w, 0, x, d, bf))
      }
    }
  }
})

test('domain edges: accepts 2^20, 2^20-ulp, 2^-40, -0, 0; rejects outside', () => {
  const v = 8
  const d = 32
  const head = CertHead.fromFloat32(new Float32Array(v * d).fill(1), v, d, true, 8)
  const edges = [X_MAX, X_MAX - 2 ** -3, 2 ** -40, -(2 ** -40), -0, 0]
  for (const e of edges) {
    const x = new Float32Array(d).fill(1)
    x[0] = e
    const res = head.screen(x, { audit: true })
    checkInvariants(head, x, res)
  }
  for (const bad of [2 ** -41, -(2 ** -41), X_MAX + 2 ** -3, NaN, Infinity, -Infinity, 3e38]) {
    const x = new Float32Array(d)
    x[7] = bad
    assert.throws(() => head.screen(x), DomainError)
  }
  const wb = new Float32Array(32 * 32).fill(1)
  wb[0] = 2 ** -41
  assert.throws(() => CertHead.fromFloat32(wb, 32, 32, true, 8), DomainError)
  wb[0] = X_MAX
  const hb = CertHead.fromFloat32(wb, 32, 32, true, 8)
  assert.equal(hb.w[0], f32ToBf16(X_MAX))
  assert.throws(() => CertHead.fromFloat32(wb, 32, 32, false, 8), DomainError)
  const wf = new Float32Array(32 * 32).fill(1)
  wf[0] = 2 ** -24
  assert.doesNotThrow(() => CertHead.fromFloat32(wf, 32, 32, false, 8))
  wf[0] = 2 ** -25
  assert.throws(() => CertHead.fromFloat32(wf, 32, 32, false, 8), DomainError)
  // unsupported shapes
  assert.throws(() => CertHead.fromFloat32(new Float32Array(32 * 48), 32, 48, true, 8), DomainError)
  assert.throws(() => CertHead.fromFloat32(new Float32Array(1 * 1056), 1, 1056, true, 8), DomainError)
  assert.throws(() => CertHead.fromFloat32(new Float32Array(0), 0, 32, true, 8), DomainError)
  assert.throws(() => CertHead.fromFloat32(new Float32Array(32 * 32), 32, 32, true, 2 as unknown as 4), DomainError)
})

test('quantization: rne ties on dyadic k+0.5 for weights and activations', () => {
  const d = 32
  const ks = [0, 1, 2, 3, -1, -2, -3, 16382, -16382]
  const x = new Float32Array(d)
  x[0] = 16383 * 2 ** -10
  for (let i = 0; i < ks.length; i++) x[i + 1] = (ks[i]! + 0.5) * 2 ** -10
  const q = new Int16Array(d)
  const norms = quantizeInto(x, 0, d, X_LIMIT, q, 0)
  assert.equal(norms.scale, 2 ** -10)
  for (let i = 0; i < ks.length; i++) {
    const k = ks[i]!
    assert.equal(q[i + 1], k % 2 === 0 ? k : k + 1, `activation tie k=${k}`)
  }
  assert.equal(q[0], X_LIMIT)
  for (let j = 0; j < d; j++) assert.ok(Math.abs(q[j]!) <= X_LIMIT)

  for (const bf of [false, true]) {
    for (const bits of [8, 4] as const) {
      const lim = 2 ** (bits - 1) - 1
      const s = 2 ** -8
      const v = 4
      const w = new Float32Array(v * d)
      const wks = [0, 1, 2, 3, -1, -2, lim - 1]
      for (let j = 0; j < d; j++) w[j] = (lim - 0.5) * s
      w[0] = lim * s
      for (let i = 0; i < wks.length; i++) w[i + 1] = (wks[i]! + 0.5) * s
      const head = CertHead.fromFloat32(w, v, d, bf, bits)
      assert.equal(head.rowNorm(0).scale, s)
      for (let i = 0; i < wks.length; i++) {
        const k = wks[i]!
        assert.equal(head.q[i + 1], k % 2 === 0 ? k : k + 1, `bf=${bf} bits=${bits} tie k=${k}`)
      }
      assert.equal(head.q[0], lim)
      let maxAbs = 0
      for (let j = 0; j < d; j++) maxAbs = Math.max(maxAbs, Math.abs(head.q[j]!))
      assert.equal(maxAbs, lim)
      const xs = new Float32Array(d).fill(16383 * 2 ** -14)
      checkInvariants(head, xs, head.screen(xs, { audit: true }))
    }
  }
})

test('aligned residuals: near-tight but sound at 1D and all-equal constructions', () => {
  for (const bf of [false, true]) {
    for (const bits of [4, 8] as const) {
      for (const d of [32, 64]) {
        const lim = 2 ** (bits - 1) - 1
        const s = 2 ** -8
        const v = 16
        const w = new Float32Array(v * d)
        for (let j = 0; j < d; j++) w[j] = (j === d - 1 ? lim : lim - 0.5) * s
        const head = CertHead.fromFloat32(w, v, d, bf, bits)
        const x = new Float32Array(d).fill(16383 * 2 ** -14)
        x[d - 1] = 0
        const res = head.screen(x, { audit: true })
        checkInvariants(head, x, res)
        assert.ok(res.audit!.maxRatio > 0.999, `ratio ${res.audit!.maxRatio} should be near 1`)
        assert.ok(res.audit!.maxRatio < 1)
      }
      // residual confined to one component aligned with a one-hot vector
      const d = 32
      const lim = 2 ** (bits - 1) - 1
      const s = 2 ** -8
      const w = new Float32Array(16 * d)
      for (let j = 0; j < d; j++) w[j] = lim * s
      w[0] = (lim - 0.5) * s
      const head = CertHead.fromFloat32(w, 16, d, bf, bits)
      const x = new Float32Array(d)
      x[0] = 16383 * 2 ** -14
      const res = head.screen(x, { audit: true })
      checkInvariants(head, x, res)
      assert.ok(res.audit!.maxRatio > 0.999)
      assert.ok(res.audit!.maxRatio < 1)
      // a shrunk radius must break the bound on the same input
      const broken = head.screen(x, { audit: true, sabotage: { shrinkRadius: 0.5 } })
      assert.ok(broken.audit!.violations > 0)
    }
  }
})

test('exact FP32 ties: lowest ID wins even when the proxy seed is higher', () => {
  for (const bf of [false, true]) {
    for (const bits of [4, 8] as const) {
      for (const d of [32, 64]) {
        const v = 64
        const x = new Float32Array(d)
        x[0] = 1
        // winner 0, proxy winners 1..5
        {
          const w = new Float32Array(v * d)
          w[0] = 0.5
          for (let i = 1; i <= 5; i++) {
            w[i * d] = 0.5
            w[i * d + 1] = 0.75
          }
          const head = CertHead.fromFloat32(w, v, d, bf, bits)
          assert.equal(head.dot(0, x), 0.5)
          assert.equal(head.dot(1, x), 0.5)
          const res = head.screen(x, { audit: true })
          checkInvariants(head, x, res)
          assert.equal(res.seed, 1)
          assert.equal(res.token, 0)
          assert.equal(head.dense(x), 0)
          assert.ok(res.candidates.includes(0))
          assert.equal(head.screen(x, { sabotage: { incumbentTies: true } }).token, 1)
        }
        // winner 5, proxy winners 7, 9, 11; rows 0..4 are zero
        {
          const w = new Float32Array(v * d)
          w[5 * d] = 0.5
          for (const i of [7, 9, 11]) {
            w[i * d] = 0.5
            w[i * d + 1] = 0.75
          }
          const head = CertHead.fromFloat32(w, v, d, bf, bits)
          assert.equal(head.dot(5, x), 0.5)
          assert.equal(head.dot(7, x), 0.5)
          const res = head.screen(x, { audit: true })
          checkInvariants(head, x, res)
          assert.equal(res.seed, 7)
          assert.equal(res.token, 5)
          assert.equal(head.dense(x), 5)
          assert.deepEqual(res.candidates, [5, 9, 11])
        }
      }
    }
  }
})

test('duplicate rows and the fallback boundary floor(v/8)', () => {
  const d = 32
  for (const bf of [false, true]) {
    for (const bits of [4, 8] as const) {
      const x = new Float32Array(d)
      x[0] = 1
      for (const v of [8, 16, 20, 24, 32]) {
        const m = Math.floor(v / 8)
        for (const r of [m, m + 1]) {
          const w = new Float32Array(v * d)
          for (let i = 0; i < r; i++) w[i * d] = 1
          const head = CertHead.fromFloat32(w, v, d, bf, bits)
          const res = head.screen(x, { audit: true })
          checkInvariants(head, x, res)
          assert.equal(res.seed, 0)
          assert.equal(res.token, 0)
          assert.equal(res.candidates.length, r - 1)
          assert.equal(res.fallback, r > m)
          assert.equal(res.fallback, r === m + 1)
        }
      }
      // all rows identical: every tie survives, so the dense fallback runs
      {
        const v = 16
        const w = new Float32Array(v * d).fill(1)
        const head = CertHead.fromFloat32(w, v, d, bf, bits)
        const res = head.screen(x, { audit: true })
        checkInvariants(head, x, res)
        assert.equal(res.seed, 0)
        assert.equal(res.token, 0)
        assert.equal(res.candidates.length, v - 1)
        assert.equal(res.fallback, true)
        assert.equal(res.rowsRefined, v + 1)
      }
    }
  }
})

test('max width 1024: signed-code extremes and exact integer proxy dot', () => {
  const d = 1024
  const v = 8
  const s = 2 ** -8
  for (const bits of [8, 4] as const) {
    const lim = 2 ** (bits - 1) - 1
    const w = new Float32Array(v * d)
    for (let i = 0; i < v; i++) {
      for (let j = 0; j < d; j++) {
        const sign = i === 0 ? 1 : i === 1 ? -1 : (j + i) % 2 === 0 ? 1 : -1
        w[i * d + j] = lim * s * sign
      }
    }
    for (const bf of [false, true]) {
      const head = CertHead.fromFloat32(w, v, d, bf, bits)
      for (let i = 0; i < v; i++) {
        for (let j = 0; j < d; j++) {
          const expected = i === 0 ? lim : i === 1 ? -lim : (j + i) % 2 === 0 ? lim : -lim
          assert.equal(head.q[i * d + j], expected)
        }
      }
      const a1 = new Float32Array(d).fill(16383 * 2 ** -14)
      const a2 = new Float32Array(d).fill(-(16383 * 2 ** -14))
      const alt = new Float32Array(d)
      for (let j = 0; j < d; j++) alt[j] = (j % 2 === 0 ? 1 : -1) * 16383 * 2 ** -14
      for (const x of [a1, a2, alt]) {
        const res = head.screen(x, { audit: true })
        checkInvariants(head, x, res)
        assert.equal(res.audit!.violations, 0)
      }
      const res0 = head.screen(a1, { audit: true })
      assert.equal(res0.token, 0)
      // proxy dot = 1024 * lim * 16383 fits in int32 with < 1% headroom
      assert.ok(d * lim * 16383 < 2 ** 31)
      assert.equal(d * lim * 16383 < 2 ** 31, true)
      assert.equal(head.centers[0], d * lim * 16383 * (2 ** -14) * s)
    }
  }
})

test('fromPacked reproduces fromFloat32 screening', () => {
  const rand = mulberry32(0x5eed)
  const v = 16
  const d = 64
  const head = CertHead.fromFloat32(roundTo(randn(rand, v * d), true), v, d, true, 8)
  const packed = CertHead.fromPacked(v, d, true, head.w, head.q, head.norms)
  for (let k = 0; k < 20; k++) {
    const x = makeVector(rand, head, k % 6)
    const a = head.screen(x, { audit: true })
    const b = packed.screen(x, { audit: true })
    assert.deepEqual(b, a)
  }
  assert.throws(() => CertHead.fromPacked(v, d, true, new Uint16Array(3), head.q, head.norms), DomainError)
  assert.throws(() => CertHead.fromPacked(v, d, true, head.w, head.q, new Float64Array(3)), DomainError)
})

test('selection invariants: randomized adversarial cases', (t) => {
  const rand = mulberry32(0xc0ffee)
  let cases = 0
  let maxRatio = 0
  let violations = 0
  const configs = [
    { bf: false, bits: 8 as const, v: 16, d: 32 },
    { bf: true, bits: 8 as const, v: 16, d: 32 },
    { bf: false, bits: 4 as const, v: 16, d: 32 },
    { bf: true, bits: 4 as const, v: 16, d: 32 },
    { bf: false, bits: 8 as const, v: 32, d: 64 },
    { bf: true, bits: 4 as const, v: 32, d: 64 },
    { bf: false, bits: 4 as const, v: 24, d: 96 },
    { bf: true, bits: 8 as const, v: 24, d: 96 },
    { bf: false, bits: 8 as const, v: 12, d: 128 },
    { bf: true, bits: 4 as const, v: 12, d: 128 },
    { bf: true, bits: 8 as const, v: 8, d: 576 },
    { bf: false, bits: 4 as const, v: 8, d: 576 },
  ]
  for (const cfg of configs) {
    for (let h = 0; h < 2; h++) {
      const mode = (h * 2 + Math.floor(rand() * 2)) % 4
      const head = CertHead.fromFloat32(makeWeights(rand, cfg.v, cfg.d, cfg.bf, mode), cfg.v, cfg.d, cfg.bf, cfg.bits)
      for (let k = 0; k < 60; k++) {
        const x = makeVector(rand, head, k % 6)
        const res = head.screen(x, { audit: true, sabotage: HONEST })
        checkInvariants(head, x, res)
        assert.equal(head.choose(x, true), res.token)
        assert.equal(head.choose(x, false), head.dense(x))
        violations += res.audit!.violations
        if (res.audit!.maxRatio > maxRatio) maxRatio = res.audit!.maxRatio
        cases++
      }
    }
  }
  t.diagnostic(`randomized adversarial: cases=${cases} maxRatio=${maxRatio} violations=${violations}`)
  console.log(`# adversarial randomized: cases=${cases} maxRatio=${maxRatio} violations=${violations}`)
  assert.equal(violations, 0)
  assert.ok(maxRatio < 1)
})

test('maximization search: hill-climb ratio stays below 1', (t) => {
  const rand = mulberry32(0xbadc0de)
  let best = 0
  let bestInfo = ''
  let evals = 0
  const heads: CertHead[] = []
  for (const [bf, bits, v, d] of [
    [false, 8, 16, 32],
    [true, 4, 16, 32],
    [false, 4, 32, 64],
    [true, 8, 32, 64],
  ] as const) {
    const w = roundTo(randn(rand, v * d), bf)
    heads.push(CertHead.fromFloat32(w, v, d, bf, bits))
  }
  {
    // crafted all-equal residual head that starts near ratio 0.99999
    const d = 32
    const v = 16
    const lim = 7
    const s = 2 ** -8
    const w = new Float32Array(v * d)
    for (let j = 0; j < d; j++) w[j] = (j === d - 1 ? lim : lim - 0.5) * s
    heads.push(CertHead.fromFloat32(w, v, d, true, 4))
  }
  const evaluate = (head: CertHead, x: Float32Array): number => {
    const res = head.screen(x, { audit: true })
    evals++
    assert.equal(res.audit!.violations, 0)
    assert.equal(res.token, head.dense(x))
    const ratio = res.audit!.maxRatio
    if (ratio > best) {
      best = ratio
      bestInfo = `v=${head.v} d=${head.d} bf16=${head.bf16} bits=${head.bf16 && head.v === 16 ? 4 : 8}`
    }
    return ratio
  }
  for (const head of heads) {
    const seeds: Float32Array[] = []
    seeds.push(sanitizeVec(randn(rand, head.d)))
    for (let r = 0; r < Math.min(3, head.v); r++) {
      const res = rowResiduals(head, r)
      const x = new Float32Array(head.d)
      for (let j = 0; j < head.d; j++) x[j] = res[j]!
      seeds.push(sanitizeVec(x))
    }
    const ones = new Float32Array(head.d).fill(16383 * 2 ** -14)
    seeds.push(new Float32Array(ones))
    const zerosLast = new Float32Array(ones)
    zerosLast[head.d - 1] = 0
    seeds.push(zerosLast)
    for (const seed of seeds) {
      let cur = new Float32Array(seed)
      let curScore = evaluate(head, cur)
      for (let iter = 0; iter < 150; iter++) {
        const cand = new Float32Array(cur)
        const moves = 1 + Math.floor(rand() * 3)
        for (let m = 0; m < moves; m++) {
          const j = Math.floor(rand() * head.d)
          const kind = Math.floor(rand() * 4)
          if (kind === 0) {
            cand[j] = X_PAL[Math.floor(rand() * X_PAL.length)]!
          } else if (kind === 1) {
            const base = cand[j]! === 0 ? 1 : cand[j]!
            cand[j] = base * (rand() < 0.5 ? 2 : 0.5) * (rand() < 0.5 ? 1 : -1)
          } else if (kind === 2) {
            const delta = Math.floor(rand() * 5) - 2
            cand[j] = bitsToF32((f32Bits(cand[j]!) + delta) >>> 0)
          } else {
            cand[j] = rand() < 0.5 ? 0 : -0
          }
        }
        sanitizeVec(cand)
        const score = evaluate(head, cand)
        if (score >= curScore) {
          cur = cand
          curScore = score
        }
      }
    }
  }
  t.diagnostic(`hill-climb: evals=${evals} bestRatio=${best} (${bestInfo})`)
  console.log(`# adversarial hill-climb: evals=${evals} bestRatio=${best} ${bestInfo}`)
  assert.ok(best < 1, `ratio ${best} must stay below 1`)
})
