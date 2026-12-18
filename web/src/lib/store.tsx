import { createContext, useContext, useEffect, useState, type ReactNode } from 'react'
import { CertHead } from '@core/certhead/index.ts'
import { loadArtifact, type ArtifactMeta } from '@core/model/artifact.ts'
import { GptNeoxBody } from '@core/model/gptneox.ts'
import { BpeTokenizer } from '@core/model/tokenizer.ts'
import { buildSynthetic } from './synthetic.ts'

export interface Fixtures {
  vectors: Float32Array[]
  tokens: number[]
  bounds: number[]
  prompts: string[]
  steps: number
  tokenStrings?: string[]
  promptIds?: number[]
  promptIdBounds?: number[]
}

export interface DemoData {
  kind: 'pythia' | 'synthetic' | 'smollm2'
  label: string
  head: CertHead
  shortlist: number[]
  fixtures: Fixtures
  body?: GptNeoxBody
  tokenizer?: BpeTokenizer
  tokenText: (id: number) => string
  meta?: ArtifactMeta
}

export type Phase = { state: 'loading'; stage: string } | { state: 'ready' }

interface Demo {
  data: DemoData
  phase: Phase
}

const DemoContext = createContext<Demo | null>(null)

export function DemoProvider({ children }: { children: ReactNode }) {
  const [demo, setDemo] = useState<Demo>({ data: null as unknown as DemoData, phase: { state: 'loading', stage: 'probing artifacts' } })

  useEffect(() => {
    let alive = true
    void (async () => {
      try {
        const stage = (s: string) => alive && setDemo((d) => ({ ...d, phase: { state: 'loading', stage: s } }))
        const art = await loadArtifact('/artifacts/pythia', undefined, stage)
        stage('tokenizer')
        const tokenizer = await BpeTokenizer.fromUrls(
          '/artifacts/pythia/vocab.json',
          '/artifacts/pythia/merges.txt',
          art.meta.tokenizer?.added ?? [],
        )
        stage('body')
        const body = new GptNeoxBody(art.body!.config, art.body!.tensors)
        const data: DemoData = {
          kind: 'pythia',
          label: 'pythia-14m · 50304×128 FP16',
          head: art.head,
          shortlist: art.meta.shortlist,
          fixtures: {
            vectors: art.fixtureVectors,
            tokens: art.fixtureTokens,
            bounds: art.meta.fixtures.tokenBounds,
            prompts: art.meta.prompts,
            steps: art.meta.steps,
              promptIds: art.meta.fixtures.promptIdFlat,
              promptIdBounds: art.meta.fixtures.promptIdBounds,
          },
          body,
          tokenizer,
          tokenText: (id) => tokenizer.decode([id]),
          meta: art.meta,
        }
        if (alive) setDemo({ data, phase: { state: 'ready' } })
      } catch (err) {
        console.warn('artifact load failed, using synthetic head:', err)
        if (alive) setDemo({ data: buildSynthetic(), phase: { state: 'ready' } })
      }
    })()
    return () => {
      alive = false
    }
  }, [])

  return <DemoContext.Provider value={demo}>{children}</DemoContext.Provider>
}

export function useDemo(): Demo {
  const d = useContext(DemoContext)
  if (!d) throw new Error('useDemo outside provider')
  return d
}

/** Lazy loader for the optional SmolLM2 replay artifact. */
export function useSmollm2() {
  const [state, setState] = useState<{ data: DemoData | null; loading: boolean; error: string | null }>({
    data: null,
    loading: false,
    error: null,
  })
  const load = async () => {
    setState({ data: null, loading: true, error: null })
    try {
      const art = await loadArtifact('/artifacts/smollm2')
      const strings = art.meta.tokenStrings ?? []
      const byToken = new Map<number, string>()
      art.fixtureTokens.forEach((t, i) => {
        if (!byToken.has(t)) byToken.set(t, strings[i] ?? `#${t}`)
      })
      setState({
        data: {
          kind: 'smollm2',
          label: 'SmolLM2-135M · 49152×576 BF16 (replay)',
          head: art.head,
          shortlist: art.meta.shortlist,
          fixtures: {
            vectors: art.fixtureVectors,
            tokens: art.fixtureTokens,
            bounds: art.meta.fixtures.tokenBounds,
            prompts: art.meta.prompts,
            steps: art.meta.steps,
            tokenStrings: strings,
          },
          tokenText: (id) => byToken.get(id) ?? `#${id}`,
        },
        loading: false,
        error: null,
      })
    } catch (err) {
      setState({ data: null, loading: false, error: String(err) })
    }
  }
  return { ...state, load }
}
