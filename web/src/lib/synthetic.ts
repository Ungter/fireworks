import { CertHead, f32ToFp16, fp16ToF32 } from '@core/certhead/index.ts'
import type { DemoData } from './store.tsx'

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

/**
 * Fallback head when no model artifact has been extracted: a 4096x128 FP16
 * gaussian head with a few crafted rows (near-ties, a dominant row, an
 * aligned-residual trap). The certificate covers it exactly like a real head;
 * only the "language model" part is missing.
 */
export function buildSynthetic(): DemoData {
  const rand = mulberry32(0xc0ffee)
  const v = 4096
  const d = 128
  const w = new Float32Array(v * d)
  for (let i = 0; i < w.length; i++) w[i] = fp16ToF32(f32ToFp16(gauss(rand) * 0.8))
  // row 7: strong winner on a sparse direction
  for (let j = 0; j < d; j += 7) w[7 * d + j] = 1.5
  // rows 100..103: exact duplicates -> forced ties, lowest ID wins
  for (let j = 0; j < d; j++) {
    const val = fp16ToF32(f32ToFp16(gauss(rand)))
    for (const i of [100, 101, 102, 103]) w[i * d + j] = val
  }
  // row 2048: aligned-residual trap (coarse scale from a big second component)
  w[2048 * d] = 3 + 1 / 64
  w[2048 * d + 1] = -127 / 16
  const head = CertHead.fromFloat32(w, v, d, false, 8)

  const vectors: Float32Array[] = []
  const tokens: number[] = []
  const bounds: number[] = [0]
  const prompts: string[] = []
  for (let p = 0; p < 8; p++) {
    prompts.push(`synthetic-${p}`)
    for (let s = 0; s < 12; s++) {
      const x = new Float32Array(d)
      if (p === 3 && s === 4) {
        x[1] = 1 // poke the trap row
      } else {
        for (let j = 0; j < d; j++) x[j] = gauss(rand)
      }
      vectors.push(x)
      tokens.push(head.dense(x))
    }
    bounds.push(vectors.length)
  }

  // static shortlist: top 32 ids by mean proxy center
  const mean = new Float64Array(v)
  for (const x of vectors) {
    head.screen(x)
    for (let i = 0; i < v; i++) mean[i] = mean[i]! + head.centers[i]!
  }
  const shortlist = [...mean.keys()].sort((a, b) => mean[b]! - mean[a]!).slice(0, 32)

  return {
    kind: 'synthetic',
    label: 'synthetic head · 4096×128 FP16',
    head,
    shortlist,
    fixtures: { vectors, tokens, bounds, prompts, steps: 12 },
    tokenText: (id) => `#${id}`,
  }
}
