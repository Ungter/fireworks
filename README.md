# fireworkswaves · CertHead

**CertHead** aims to speed up greedy decoding without changing the winning token.
Our [edge target](docs/proposal-04-certhead.md) is **LiquidAI/LFM3-1.7B** with a packed
INT4 body, a tied BF16 output head and a packed INT6 proxy. Contract v2 (width 2,048, INT6,
D ≤ 69), the C++/TS oracle and the proofs cover that width; the LFM3-1.7B baseline is
measured on saved vectors (FP32 body, tied BF16 head) and the official Q4_K_M GGUF's Q6_K
head is screened against an emulation of llama.cpp's kernel. The web demo still runs the
INT8 prototype on smaller models.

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
| LFM3-1.7B baseline (FP32 body, tied BF16 head, 16 prompts × 24 steps) | measured — 384 positions: 0 decision errors, 0 bound violations, 4 seed errors rescued, mean 4.31 rows rescored; head step 30.0 ms dense vs 16.2 ms INT6 screen (1.86×); simulated INT4 body (153 layers): 324/384 tokens differ from the FP32 body, its vectors replay with 0 errors / 0 violations |
| [Roadmap step 6: llama.cpp / GGUF](docs/proposal-04-certhead.md#roadmap-and-benchmarks) | integrated as a patch on pinned llama.cpp `e922afc6` (`tools/llama_patch/`, `CERTHEAD_SCREEN=1`, guarded: Q6_K host head + F32 hidden, no LoRA/scales/Hadamard, greedy-only samplers): screens the tied Q6_K head of the official Q4_K_M GGUF, rescores survivors with llama.cpp's own `ggml_vec_dot_q6_K_q8_K`, full-scan fallback — 16 prompts × 24 steps: 384/384 tokens identical to stock llama.cpp, 96 audited positions 0 violations, 0 pick mismatches (worst use 12.0%); standalone NumPy screen: 0 violations/0 mismatches on 384 vectors (`tools/gguf_red_test.py` keeps the x-based false negative); kernel bounds measured, not proved |
| Paired llama.cpp trials (step 7, no energy) | 4 prompts × 24 steps × 3 alternating rounds: tokens identical 3/3; per-round gains +12.6%, −6.8%, +4.6% (median +4.6%, noisy); max sampled peak RSS 1.944 GB vs 2.204 GB |
| C++ INT8 prototype, 3 models, 896 positions | done — 0 decision errors (`experiments/certhead-results.json`) |
| TS port of head + GPT-NeoX body + tokenizer | done — matches C++ harness stats and torch tokens on all 384 pythia positions |
| Web demo | done — runs fully client-side |
| Machine-checked bound proof (AnTT, `proof/math/`) | 298 declarations admitted, 0 rejected: row-bound arithmetic at γ(m+5) for depth D ≤ 69 and width ≤ 2048 (contract v2), upper rounding (`upper_ge`), FMA reference model, `row_certified` — conditional on the open model links in `docs/rattle-proof-status.md` |
| Machine-checked selection layer (Rattle, `proof/certhead/`) | done — integer accumulation, certified pick, fallback |
| Rattle refinement of the running bound code | open — the running kernel has not been proved to compute the modelled bounds |

To re-check both proofs on a fresh Linux/WSL machine without the 4–6 h Rattle bootstrap:
`proof/reproduce.sh` (pinned Rattle checkout + prebuilt `antt`/`rattle` from the
[`proof-binaries`](https://github.com/Ungter/fireworks/releases/tag/proof-binaries) release;
AnTT check in seconds, Rattle crate build + tests in minutes — see `docs/rattle-proof-status.md`).

AI assistance (Empryo / Nexus) was used to build the port and demo; disclosed per the
buildathon rules.

