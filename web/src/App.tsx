import { useState } from 'react'
import { DemoProvider, useDemo } from './lib/store.tsx'
import Overview from './pages/Overview.tsx'
import PriorWork from './pages/PriorWork.tsx'
import { Lab } from './pages/Lab.tsx'
import { Proof } from './pages/Proof.tsx'
import { Generate } from './pages/Generate.tsx'
import { Replay } from './pages/Replay.tsx'

const TABS = [
  { id: 'overview', label: 'Overview' },
  { id: 'lab', label: 'Selection lab' },
  { id: 'proof', label: 'Guarantee' },
  { id: 'generate', label: 'Generate' },
  { id: 'replay', label: 'Replay' },
  { id: 'prior', label: 'Prior work' },
] as const

type TabId = (typeof TABS)[number]['id']

function Shell() {
  const [tab, setTab] = useState<TabId>('overview')
  const { data, phase } = useDemo()
  return (
    <div className="app">
      <header className="app-header">
        <span className="logo">
          Cert<span>Head</span>
        </span>
        <span className="sub">certified greedy decoding · proposal 04 · ultra-fast buildathon</span>
        <span style={{ marginLeft: 'auto' }}>
          {phase.state === 'loading' && (
            <span className="chip accent">
              <span className="spinner" /> {phase.stage}
            </span>
          )}
          {phase.state === 'ready' && (
            <span className={`chip ${data.kind === 'pythia' ? 'ok' : 'warn'}`}>{data.label}</span>
          )}
        </span>
      </header>
      <nav className="tabs">
        {TABS.map((t) => (
          <button key={t.id} className={`tab${tab === t.id ? ' active' : ''}`} onClick={() => setTab(t.id)}>
            {t.label}
          </button>
        ))}
      </nav>
      {phase.state !== 'ready' ? (
        <p className="lead">
          <span className="spinner" /> {phase.stage}…
        </p>
      ) : (
        <>
          {tab === 'overview' && <Overview />}
          {tab === 'lab' && <Lab />}
          {tab === 'proof' && <Proof />}
          {tab === 'generate' && <Generate />}
          {tab === 'replay' && <Replay />}
          {tab === 'prior' && <PriorWork />}
        </>
      )}
      <footer className="footer">
        Everything on this page runs client-side: the transformer body, the contract FP32 scorer and the
        certified screen are all TypeScript in your browser. Browser timings are reference measurements on
        this machine; the evidence table on the Overview tab is the single-thread C++ harness. AI assistance
        (Empryo / Nexus) was used to build this demo and is disclosed per the buildathon rules.
      </footer>
    </div>
  )
}

export function App() {
  return (
    <DemoProvider>
      <Shell />
    </DemoProvider>
  )
}
