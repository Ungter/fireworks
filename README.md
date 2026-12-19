# fireworkswaves · CertHead

**CertHead** aims to speed up greedy decoding without changing the winning token.
Our [edge target](docs/proposal-04-certhead.md) is **LiquidAI/LFM3-1.7B** with a packed
INT4 body, a tied BF16 output head and a packed INT6 proxy. The current prototype
uses INT8 on smaller models; it does not yet run LFM3.

| | |
|---|---|
| `docs/proposal-04-certhead.md` | the proposal (proposal 04, Indie track) |
| `docs/certified-greedy-report.md` | C++ experiment report + reproduction commands |
| `docs/contract.md` | the frozen contract: arithmetic, domain, tie rules, verification status |
| `docs/prior-work.md` | prior work (verified-progress, LeanSonic, Rattle) + buildathon rules |
| `experiments/` | C++/Python prototype harness (`certhead.cpp`, `certhead.py`, results JSON) |
| `src/certhead/` | TypeScript port of the head: contract FP32 scorer, certified screen, audit, sabotage knobs |
| `src/model/` | GPT-NeoX body forward, byte-level BPE tokenizer, artifact loader, replay helpers |
| `web/` | browser demo (Vite + React): selection lab, guarantee playground, live generation, replay, prior work |
| `tools/` | `extract.py` (model → demo artifacts), `bench.ts` (paired-sweep benchmark) |
| `test/` | `core` (ported C++ fixtures), `adversarial` (bound attacks), `model` (real-data replay, body parity, tokenizer) |

## Web demo

```sh
npm install
python tools/extract.py                    # pythia-14m → web/public/artifacts/pythia (~38 MB)
python tools/extract.py --model smollm2    # optional SmolLM2-135M replay set (~87 MB)
npm run dev                                # http://localhost:5173
```

Everything runs client-side — the transformer body, the contract FP32 scorer and the
certified screen are TypeScript in the browser. Without extraction the demo falls back to a
synthetic 4096×128 head (the certificate covers it exactly the same; only the language-model
part is missing). Artifacts are gitignored; `tools/extract.py` needs `torch`, `transformers`,
`huggingface_hub`, `numpy`.

Demo tabs:

- **Overview** — pitch, four steps, evidence table from `experiments/certhead-results.json`.
- **Selection lab** — one real hidden vector: the certified funnel (upper bounds vs the
  winner score), the rescored rows, the static top-32 shortlist losing the winner.
- **Guarantee** — the radius derivation, live row audits (one vector, all 384 positions,
  adversarial search), sabotage knobs + crafted red cases.
- **Generate** — pythia-14m greedy generation in the browser with dense / CertHead / top-32
  heads side by side: token agreement, head ms, bytes touched, rows rescored.
- **Replay** — 384 stored positions replayed against torch reference tokens; pythia and
  SmolLM2; numbers compared with the C++ harness.
- **Prior work** — what already exists and where CertHead differs.

## Tests and bench

```sh
npm test                      # node --test test/*.test.ts (needs the pythia artifact)
npm run typecheck
npm run bench                 # paired sweeps: dense vs screened, bytes, survivors
npm run bench -- smollm2
npm run build
```

## Status

| | |
|---|---|
| [LFM3-1.7B edge target](docs/rattle-proof-status.md) | contract v2 + proofs at width 2,048 / INT6 / depth D ≤ 69 done (`docs/contract.md` §9); baseline fixtures and replay see `docs/certified-greedy-report.md` |
| [Roadmap step 6: llama.cpp / GGUF](docs/proposal-04-certhead.md#roadmap-and-benchmarks) | planned — screen the official Q4_K_M file’s tied Q6_K head directly and compare greedy IDs and throughput against stock llama.cpp on the same file |
| C++ INT8 prototype, 3 models, 896 positions | done — 0 decision errors (`experiments/certhead-results.json`) |
| TS port of head + GPT-NeoX body + tokenizer | done — matches C++ harness stats and torch tokens on all 384 pythia positions |
| Web demo | done — runs fully client-side |
| Machine-checked bound proof (AnTT, `proof/math/`) | 289 declarations admitted, 0 rejected: row-bound arithmetic at γ(m+5) for depth D ≤ 69 and width ≤ 2048 (contract v2), FMA reference model, `row_certified` — conditional on the open model links in `docs/rattle-proof-status.md` |
| Machine-checked selection layer (Rattle, `proof/certhead/`) | done — integer accumulation, certified pick, fallback |
| Rattle refinement of the running bound code | open — the running kernel has not been proved to compute the modelled bounds |

To re-check both proofs on a fresh Linux/WSL machine without the 4–6 h Rattle bootstrap:
`proof/reproduce.sh` (pinned Rattle checkout + prebuilt `antt`/`rattle` from the
[`proof-binaries`](https://github.com/Ungter/fireworks/releases/tag/proof-binaries) release;
AnTT check in seconds, Rattle crate build + tests in minutes — see `docs/rattle-proof-status.md`).

AI assistance (Empryo / Nexus) was used to build the port and demo; disclosed per the
buildathon rules.

