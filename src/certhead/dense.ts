import { bf16ToF32, f32, fp16ToF32 } from './math.ts'

// Scratch lanes for the reduction tree (synchronous, non-reentrant).
const lanes = new Float64Array(32)
const tree = new Float64Array(8)

/**
 * The contract reference scorer: the exact FP32 reduction shape of
 * `dense_dot` in experiments/certhead.cpp —
 *
 *   four independent 8-lane fused-multiply-add streams over 32-element blocks,
 *   then FP32 pairwise sums (a+b)+(c+e), then a 128-bit fold and a 4->2->1
 *   shuffle fold, each addition rounded to FP32.
 *
 * `Math.fround(acc + w * x)` is a DOUBLE-rounded step, not a single-rounded
 * FMA: the product of two binary32 values is exact in binary64, the sum rounds
 * to binary64, then the narrowing rounds to binary32. When the binary64 sum
 * lands on a binary32 midpoint the result can differ from `fmaf` by one
 * binary32 ulp and flip a tie — so this scorer is not bit-identical to the C++
 * FMA oracle. Weights are packed FP16/BF16 decoded exactly; inputs come
 * straight from a Float32Array.
 */
export function denseDot(w: Uint16Array, off: number, x: Float32Array, d: number, bf16: boolean): number {
  lanes.fill(0)
  const dec = bf16 ? bf16ToF32 : fp16ToF32
  for (let j = 0; j < d; j += 32) {
    for (let l = 0; l < 8; l++) {
      const k = off + j + l
      lanes[l] = f32(lanes[l]! + dec(w[k]!) * x[j + l]!)
      lanes[8 + l] = f32(lanes[8 + l]! + dec(w[k + 8]!) * x[j + 8 + l]!)
      lanes[16 + l] = f32(lanes[16 + l]! + dec(w[k + 16]!) * x[j + 16 + l]!)
      lanes[24 + l] = f32(lanes[24 + l]! + dec(w[k + 24]!) * x[j + 24 + l]!)
    }
  }
  // (a + b) + (c + e), lane-wise FP32
  for (let l = 0; l < 8; l++) tree[l] = f32(f32(lanes[l]! + lanes[8 + l]!) + f32(lanes[16 + l]! + lanes[24 + l]!))
  // lower 128 + upper 128
  const y0 = f32(tree[0]! + tree[4]!)
  const y1 = f32(tree[1]! + tree[5]!)
  const y2 = f32(tree[2]! + tree[6]!)
  const y3 = f32(tree[3]! + tree[7]!)
  // y + movehl(y, y)  ->  [y0 + y2, y1 + y3, ...]; then lane0 + lane1
  return f32(f32(y0 + y2) + f32(y1 + y3))
}
