import type { NeoXConfig, Tensor } from './artifact.ts'

/** Abramowitz & Stegun 7.1.26: |eps| < 1.5e-7 absolute, matching torch's
 *  float32 erf closely enough for the body (the head contract is unaffected). */
export function erf(x: number): number {
  const sign = x < 0 ? -1 : 1
  const a = Math.abs(x)
  const t = 1 / (1 + 0.3275911 * a)
  const y =
    1 -
    ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) *
      t *
      Math.exp(-a * a)
  return sign * y
}

const gelu = (x: number) => 0.5 * x * (1 + erf(x * Math.SQRT1_2))

function matvec(
  w: Float64Array,
  b: Float64Array | null,
  x: Float64Array,
  out: Float64Array,
  outDim: number,
  inDim: number,
): void {
  for (let o = 0; o < outDim; o++) {
    let s = b ? b[o]! : 0
    const base = o * inDim
    for (let i = 0; i < inDim; i++) s += w[base + i]! * x[i]!
    out[o] = s
  }
}

function layerNorm(
  x: Float64Array,
  w: Float64Array,
  b: Float64Array,
  eps: number,
  out: Float64Array,
  n: number,
): void {
  let mean = 0
  for (let i = 0; i < n; i++) mean += x[i]!
  mean /= n
  let v = 0
  for (let i = 0; i < n; i++) {
    const t = x[i]! - mean
    v += t * t
  }
  v /= n
  const inv = 1 / Math.sqrt(v + eps)
  for (let i = 0; i < n; i++) out[i] = (x[i]! - mean) * inv * w[i]! + b[i]!
}

interface LayerWeights {
  ln1w: Float64Array
  ln1b: Float64Array
  ln2w: Float64Array
  ln2b: Float64Array
  qkvW: Float64Array
  qkvB: Float64Array
  attnW: Float64Array
  attnB: Float64Array
  h4W: Float64Array
  h4B: Float64Array
  backW: Float64Array
  backB: Float64Array
  kCache: Float64Array
  vCache: Float64Array
}

/**
 * GPT-NeoX transformer body (pythia-14m) in float64 arithmetic with FP16
 * packed weights decoded once at load. Single stream, incremental KV cache.
 *
 *   per layer (use_parallel_residual):
 *     ln = LayerNorm(x)
 *     x  = x + Attention(ln) + MLP(ln)
 *   rotary on the first rotary_pct of each head's dims; causal softmax;
 *   fused QKV layout is per-head [q, k, v] slices.
 */
export class GptNeoxBody {
  readonly cfg: NeoXConfig
  readonly hidden: number
  readonly heads: number
  readonly headDim: number
  readonly rotDim: number
  readonly layers: LayerWeights[] = []
  readonly invFreq: Float64Array
  private readonly embed: Float64Array
  private readonly finalLnW: Float64Array
  private readonly finalLnB: Float64Array
  private readonly capacity: number
  private len = 0

  // scratch
  private readonly x: Float64Array
  private readonly ln: Float64Array
  private readonly qkv: Float64Array
  private readonly attn: Float64Array
  private readonly attnOut: Float64Array
  private readonly mlpIn: Float64Array
  private readonly h4: Float64Array
  private readonly mlpOut: Float64Array
  private readonly scores: Float64Array
  private readonly cosJ: Float64Array
  private readonly sinJ: Float64Array

  constructor(cfg: NeoXConfig, tensors: Map<string, Tensor>) {
    this.cfg = cfg
    this.hidden = cfg.hidden_size
    this.heads = cfg.num_attention_heads
    this.headDim = this.hidden / this.heads
    this.rotDim = Math.floor(this.headDim * cfg.rotary_pct)
    const half = this.rotDim / 2
    this.invFreq = new Float64Array(half)
    for (let j = 0; j < half; j++) this.invFreq[j] = Math.exp((-2 * j * Math.log(cfg.rotary_emb_base)) / this.rotDim)
    const get = (name: string): Float64Array => {
      const t = tensors.get(name)
      if (!t) throw new Error(`missing tensor ${name}`)
      return t.data
    }
    this.embed = get('embed_in.weight')
    this.finalLnW = get('final_layer_norm.weight')
    this.finalLnB = get('final_layer_norm.bias')
    this.capacity = 2048
    for (let i = 0; i < cfg.num_hidden_layers; i++) {
      const p = `layers.${i}`
      this.layers.push({
        ln1w: get(`${p}.input_layernorm.weight`),
        ln1b: get(`${p}.input_layernorm.bias`),
        ln2w: get(`${p}.post_attention_layernorm.weight`),
        ln2b: get(`${p}.post_attention_layernorm.bias`),
        qkvW: get(`${p}.attention.query_key_value.weight`),
        qkvB: get(`${p}.attention.query_key_value.bias`),
        attnW: get(`${p}.attention.dense.weight`),
        attnB: get(`${p}.attention.dense.bias`),
        h4W: get(`${p}.mlp.dense_h_to_4h.weight`),
        h4B: get(`${p}.mlp.dense_h_to_4h.bias`),
        backW: get(`${p}.mlp.dense_4h_to_h.weight`),
        backB: get(`${p}.mlp.dense_4h_to_h.bias`),
        kCache: new Float64Array(this.capacity * this.hidden),
        vCache: new Float64Array(this.capacity * this.hidden),
      })
    }
    this.x = new Float64Array(this.hidden)
    this.ln = new Float64Array(this.hidden)
    this.qkv = new Float64Array(3 * this.hidden)
    this.attn = new Float64Array(this.hidden)
    this.attnOut = new Float64Array(this.hidden)
    this.mlpIn = new Float64Array(this.hidden)
    this.h4 = new Float64Array(cfg.intermediate_size)
    this.mlpOut = new Float64Array(this.hidden)
    this.scores = new Float64Array(this.capacity)
    this.cosJ = new Float64Array(half)
    this.sinJ = new Float64Array(half)
  }

  /** Optional instrumentation: called with named intermediate vectors. */
  trace: ((stage: string, v: Float64Array) => void) | null = null

  get positions(): number {
    return this.len
  }

  reset(): void {
    this.len = 0
  }

  /** Feed one token id; returns the final-layer-norm hidden vector. */
  step(token: number): Float64Array {
    if (this.len >= this.capacity) throw new Error('context capacity exceeded')
    const { hidden: h, heads: H, headDim: hd, rotDim: rot } = this
    const half = rot / 2
    const p = this.len
    const x = this.x
    const ebase = token * h
    for (let i = 0; i < h; i++) x[i] = this.embed[ebase + i]!
    this.trace?.('embed', x)

    for (let li = 0; li < this.layers.length; li++) {
      const L = this.layers[li]!
      layerNorm(x, L.ln1w, L.ln1b, this.cfg.layer_norm_eps, this.ln, h)
      this.trace?.(`l${li}.ln1`, this.ln)
      matvec(L.qkvW, L.qkvB, this.ln, this.qkv, 3 * h, h)
      this.trace?.(`l${li}.qkv`, this.qkv)

      // rotary tables for this position
      for (let j = 0; j < half; j++) {
        const angle = p * this.invFreq[j]!
        this.cosJ[j] = Math.cos(angle)
        this.sinJ[j] = Math.sin(angle)
      }

      // rotary pairs [m, m+half] on q and k (in place, pair-wise so the
      // second half never reads an already-rotated first half), then cache k/v
      for (let j = 0; j < H; j++) {
        const base = j * 3 * hd
        const kbase = p * h + j * hd
        for (let m = 0; m < half; m++) {
          const c = this.cosJ[m]!
          const s = this.sinJ[m]!
          const qa = this.qkv[base + m]!
          const qb = this.qkv[base + m + half]!
          this.qkv[base + m] = qa * c - qb * s
          this.qkv[base + m + half] = qb * c + qa * s
          const ka = this.qkv[base + hd + m]!
          const kb = this.qkv[base + hd + m + half]!
          this.qkv[base + hd + m] = ka * c - kb * s
          this.qkv[base + hd + m + half] = kb * c + ka * s
        }
        for (let m = 0; m < hd; m++) {
          L.kCache[kbase + m] = this.qkv[base + hd + m]!
          L.vCache[kbase + m] = this.qkv[base + 2 * hd + m]!
        }
      }

      // causal attention per head
      const scale = 1 / Math.sqrt(hd)
      this.attn.fill(0)
      for (let j = 0; j < H; j++) {
        const qbase = j * 3 * hd
        const kbase = j * hd
        let max = -Infinity
        for (let t = 0; t <= p; t++) {
          let s = 0
          const kb = t * h + kbase
          for (let m = 0; m < hd; m++) s += this.qkv[qbase + m]! * L.kCache[kb + m]!
          s *= scale
          this.scores[t] = s
          if (s > max) max = s
        }
        let total = 0
        for (let t = 0; t <= p; t++) {
          const e = Math.exp(this.scores[t]! - max)
          this.scores[t] = e
          total += e
        }
        const inv = 1 / total
        const obase = j * hd
        for (let t = 0; t <= p; t++) {
          const w = this.scores[t]! * inv
          const vb = t * h + kbase
          for (let m = 0; m < hd; m++) this.attn[obase + m] = this.attn[obase + m]! + w * L.vCache[vb + m]!
        }
      }

      matvec(L.attnW, L.attnB, this.attn, this.attnOut, h, h)
      this.trace?.(`l${li}.attn`, this.attnOut)
      if (this.cfg.use_parallel_residual) {
        // parallel residual: x = x + attn(ln1(x)) + mlp(ln2(x)) — both norms
        // read the layer input; x is still untouched here
        layerNorm(x, L.ln2w, L.ln2b, this.cfg.layer_norm_eps, this.mlpIn, h)
      } else {
        for (let i = 0; i < h; i++) x[i] = x[i]! + this.attnOut[i]!
        layerNorm(x, L.ln2w, L.ln2b, this.cfg.layer_norm_eps, this.mlpIn, h)
      }
      matvec(L.h4W, L.h4B, this.mlpIn, this.h4, this.cfg.intermediate_size, h)
      this.trace?.(`l${li}.h4pre`, this.h4)
      for (let i = 0; i < this.h4.length; i++) this.h4[i] = gelu(this.h4[i]!)
      matvec(L.backW, L.backB, this.h4, this.mlpOut, h, this.cfg.intermediate_size)
      if (this.cfg.use_parallel_residual) {
        for (let i = 0; i < h; i++) x[i] = x[i]! + this.attnOut[i]! + this.mlpOut[i]!
      } else {
        for (let i = 0; i < h; i++) x[i] = x[i]! + this.mlpOut[i]!
      }
      this.trace?.(`l${li}.out`, x)
    }

    const out = new Float64Array(h)
    layerNorm(x, this.finalLnW, this.finalLnB, this.cfg.layer_norm_eps, out, h)
    this.trace?.('final', out)
    this.len++
    return out
  }
}
