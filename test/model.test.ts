import test from 'node:test'
import assert from 'node:assert/strict'
import { existsSync, readFileSync } from 'node:fs'
import { loadArtifact, type ArtifactIo } from '../src/model/artifact.ts'
import { BpeTokenizer } from '../src/model/tokenizer.ts'
import { GptNeoxBody } from '../src/model/gptneox.ts'
import { replayFixtures, shortlistMisses } from '../src/model/generate.ts'

const ROOT = 'web/public/artifacts'
const fsIo: ArtifactIo = {
  json: (u) => {
    const p = `${ROOT}${u.slice('/artifacts'.length)}`
    return Promise.resolve(JSON.parse(readFileSync(p, 'utf8')))
  },
  bytes: (u) => {
    const p = `${ROOT}${u.slice('/artifacts'.length)}`
    const b = readFileSync(p)
    return Promise.resolve(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) as ArrayBuffer)
  },
}

test('pythia artifact: screened == dense == torch reference on real positions', async () => {
  const art = await loadArtifact('/artifacts/pythia', fsIo)
  assert.equal(art.meta.v, 50304)
  assert.equal(art.meta.d, 128)
  assert.equal(art.meta.packing, 'fp16')
  assert.equal(art.fixtureVectors.length, 384)

  const t0 = performance.now()
  const subset = 64
  const stats = replayFixtures(
    art.head,
    art.fixtureVectors.slice(0, subset),
    art.fixtureTokens.slice(0, subset),
  )
  const perPosition = (performance.now() - t0) / subset
  assert.equal(stats.certVsDense, 0)
  assert.equal(stats.certVsReference, 0)
  assert.ok(stats.maxSurvivors <= 50304 / 8 || stats.fallbacks > 0)
  console.log(
    `[pythia replay] ${subset} positions in ${perPosition.toFixed(1)} ms/pos, ` +
      `mean survivors ${stats.meanSurvivors.toFixed(2)}, seed errors ${stats.seedErrors}`,
  )

  const audited = replayFixtures(
    art.head,
    art.fixtureVectors.slice(0, 16),
    art.fixtureTokens.slice(0, 16),
    { audit: true },
  )
  assert.equal(audited.boundViolations, 0)
  assert.equal(audited.certVsDense, 0)
  assert.ok(audited.maxRatio < 1)
  console.log(`[pythia audit] 16 positions x 50304 rows: 0 violations, max ratio ${audited.maxRatio.toFixed(4)}`)

  const sl = shortlistMisses(art.head, art.meta.shortlist, art.fixtureVectors, art.fixtureTokens)
  assert.ok(sl.misses > 0, 'a tuned static top-32 must lose some winners')
  console.log(`[pythia shortlist] top-32 misses ${sl.misses}/384 reference winners`)
})

test('pythia body: TS forward matches torch hidden states', async () => {
  const art = await loadArtifact('/artifacts/pythia', fsIo)
  assert.ok(art.body)
  const body = new GptNeoxBody(art.body.config, art.body.tensors)
  const { fixtures } = art.meta
  let maxRel = 0
  let tokenAgree = 0
  let checked = 0
  for (let p = 0; p < fixtures.tokenBounds.length - 1; p++) {
    const from = fixtures.tokenBounds[p]!
    const to = fixtures.tokenBounds[p + 1]!
    const idsFrom = fixtures.promptIdBounds[p]!
    const idsTo = fixtures.promptIdBounds[p + 1]!
    const promptIds = fixtures.promptIdFlat.slice(idsFrom, idsTo)
    body.reset()
    let h: Float64Array | null = null
    for (const id of promptIds) h = body.step(id)
    for (let s = from; s < to; s++) {
      if (s > from) h = body.step(art.fixtureTokens[s - 1]!)
      const ref = art.fixtureVectors[s]!
      let rel = 0
      let abs = 0
      for (let i = 0; i < ref.length; i++) {
        const d = Math.abs(h![i]! - ref[i]!)
        const scale = Math.max(Math.abs(ref[i]!), 1)
        if (d / scale > rel) rel = d / scale
        if (d > abs) abs = d
      }
      if (rel > maxRel) maxRel = rel
      const hf = Float32Array.from(h!)
      if (art.head.dense(hf) === art.fixtureTokens[s]) tokenAgree++
      checked++
    }
  }
  console.log(`[pythia body] ${checked} positions: max rel hidden diff (|ref|>=1) ${maxRel.toExponential(2)}, token agreement ${tokenAgree}/${checked}`)
  assert.ok(maxRel < 2e-2, 'hidden states should track torch fp32 closely')
  assert.equal(tokenAgree, checked, 'TS body should reproduce all reference tokens')
})

test(
  'smollm2 artifact: BF16 head replays like the C++ harness',
  { skip: !existsSync(`${ROOT}/smollm2/meta.json`) && 'smollm2 artifact not extracted' },
  async () => {
    const art = await loadArtifact('/artifacts/smollm2', fsIo)
    assert.equal(art.meta.v, 49152)
    assert.equal(art.meta.d, 576)
    assert.equal(art.meta.packing, 'bf16')
    const n = 12
    const stats = replayFixtures(art.head, art.fixtureVectors.slice(0, n), art.fixtureTokens.slice(0, n))
    assert.equal(stats.certVsDense, 0)
    assert.equal(stats.certVsReference, 0)
    console.log(
      `[smollm2 replay] ${n} positions: mean survivors ${stats.meanSurvivors.toFixed(2)}, seed errors ${stats.seedErrors}`,
    )
  },
)

test('pythia tokenizer: fixtures from transformers roundtrip through the TS BPE', async () => {
  const art = await loadArtifact('/artifacts/pythia', fsIo)
  assert.ok(art.meta.tokenizer)
  const vocab = JSON.parse(readFileSync(`${ROOT}/pythia/vocab.json`, 'utf8')) as Record<string, number>
  const merges = readFileSync(`${ROOT}/pythia/merges.txt`, 'utf8')
    .split('\n')
    .filter((l) => l.length > 0 && !l.startsWith('#version'))
    .map((l) => l.trimEnd())
  const tok = new BpeTokenizer(Object.entries(vocab), merges, art.meta.tokenizer.added ?? [])
  for (const [text, ids] of Object.entries(art.meta.tokenizer.fixtures)) {
    assert.deepEqual(tok.encode(text), ids, `encode mismatch for ${JSON.stringify(text)}`)
  }
  const joined = art.meta.tokenizer.fixtures['The capital of France is']!
  assert.equal(tok.decode(joined), 'The capital of France is')
})
