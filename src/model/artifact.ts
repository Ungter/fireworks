import { fp16ToF32 } from '../certhead/math.ts'
import { CertHead } from '../certhead/index.ts'
import type { AddedToken } from './tokenizer.ts'

export interface TensorEntry {
  name: string
  shape: number[]
  dtype: 'f16' | 'f32'
  offset: number
  bytes: number
}

export interface NeoXConfig {
  hidden_size: number
  num_attention_heads: number
  num_hidden_layers: number
  intermediate_size: number
  rotary_pct: number
  rotary_emb_base: number
  layer_norm_eps: number
  use_parallel_residual: boolean
  vocab_size: number
}

export interface ArtifactMeta {
  slug: string
  model: string
  revision: string
  v: number
  d: number
  packing: 'bf16' | 'fp16'
  /** proxy code width (4, 6 or 8); absent in the INT8 prototype artifacts */
  bits?: number
  steps: number
  prompts: string[]
  shortlist: number[]
  fixtures: {
    positions: number
    vectorBytes: number
    tokenBounds: number[]
    promptIdFlat: number[]
    promptIdBounds: number[]
    tokens: number[]
  }
  body?: { file: string; tensors: TensorEntry[]; config: NeoXConfig }
  tokenizer?: { vocabFile: string; mergesFile: string; fixtures: Record<string, number[]>; added?: AddedToken[] }
  tokenStrings?: string[]
}

export interface Tensor {
  shape: number[]
  data: Float64Array
}

export interface LoadedArtifact {
  meta: ArtifactMeta
  head: CertHead
  /** position -> hidden vector (Float32, length d) */
  fixtureVectors: Float32Array[]
  /** position -> torch reference token */
  fixtureTokens: number[]
  body?: { config: NeoXConfig; tensors: Map<string, Tensor> }
}

async function fetchJson(url: string): Promise<unknown> {
  const r = await fetch(url)
  if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`)
  return r.json()
}

async function fetchBytes(url: string): Promise<ArrayBuffer> {
  const r = await fetch(url)
  if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`)
  return r.arrayBuffer()
}

/** Pluggable IO so node tests/benchmarks can load artifacts from disk. */
export interface ArtifactIo {
  json(url: string): Promise<unknown>
  bytes(url: string): Promise<ArrayBuffer>
}

const fetchIo: ArtifactIo = { json: fetchJson, bytes: fetchBytes }

/** Decode a packed FP16 blob into doubles (little-endian host assumed). */
export function decodeF16Blob(u16: Uint16Array): Float64Array {
  const out = new Float64Array(u16.length)
  for (let i = 0; i < u16.length; i++) out[i] = fp16ToF32(u16[i]!)
  return out
}

/**
 * Load a CertHead artifact directory as produced by tools/extract.py.
 * `base` is the URL prefix, e.g. '/artifacts/pythia'.
 */
export async function loadArtifact(base: string, io: ArtifactIo = fetchIo, onStage?: (s: string) => void): Promise<LoadedArtifact> {
  onStage?.('meta')
  const meta = (await io.json(`${base}/meta.json`)) as ArtifactMeta
  onStage?.('weights')
  const [packed, i8, normsBuf, fixturesBuf] = await Promise.all([
    io.bytes(`${base}/head.packed.bin`),
    io.bytes(`${base}/head.i8.bin`),
    io.bytes(`${base}/head.norms.f64.bin`),
    io.bytes(`${base}/fixtures.bin`),
  ])
  const { v, d } = meta
  const head = CertHead.fromPacked(
    v,
    d,
    meta.packing === 'bf16',
    new Uint16Array(packed),
    new Int8Array(i8),
    new Float64Array(normsBuf),
      (meta.bits ?? 8) as 4 | 6 | 8,
  )
  const positions = meta.fixtures.positions
  const vectorsFlat = new Float32Array(fixturesBuf, 0, positions * d)
  const fixtureVectors: Float32Array[] = []
  for (let i = 0; i < positions; i++) fixtureVectors.push(vectorsFlat.slice(i * d, (i + 1) * d))
  const fixtureTokens = Array.from(new Int32Array(fixturesBuf, positions * d * 4, positions))

  let body: LoadedArtifact['body']
  if (meta.body) {
    onStage?.('body')
    const blob = new Uint8Array(await io.bytes(`${base}/${meta.body.file}`))
    const tensors = new Map<string, Tensor>()
    for (const t of meta.body.tensors) {
      const u16 = new Uint16Array(blob.buffer, blob.byteOffset + t.offset, t.bytes / 2)
      tensors.set(t.name, { shape: t.shape, data: decodeF16Blob(u16) })
    }
    body = { config: meta.body.config, tensors }
  }
  return { meta, head, fixtureVectors, fixtureTokens, body }
}
