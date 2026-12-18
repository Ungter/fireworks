# CertHead · Quantize the search, not the decision

**Draft proposal 04 · Fireworks Ultra-fast Buildathon · Indie track**

**Pitch:** Speed up greedy decoding on edge CPUs without changing which token the model chooses. Use an INT8 copy of the output layer to rule out losing tokens, then prove in Rattle that the remaining work gives the same answer as the dense CPU scorer.

**Status:** The C++ prototype matched the reference at all 896 tested positions on a desktop CPU. [Parts of the math are machine-checked](rattle-proof-status.md). The proof for the running kernel, performance with a packed INT4 body and energy savings on edge hardware remain unverified.

## Why edge inference?

A developer ships an offline coding assistant on a laptop. It handles one request at a time and must reproduce saved greedy completions after a runtime update. The developer can spare some RAM, but reading the entire output layer for every token costs time and battery power.

Start with **x86-64 Linux laptops, mini PCs and edge gateways** running compact models with large vocabularies. Quantizing the transformer reduces the weight data read per step. If the output layer stays at higher precision, it can account for a larger share of that traffic. That share matters more than total parameter count.

For **SmolLM2-135M**, a full scan of the 49,152 × 576 BF16 head reads 56.6 MB of weights. An INT8 scan reads 28.3 MB before metadata and rescoring. The original weights stay resident, so the prototype needs **about 30 MB of extra RAM**. This trade is for devices limited by memory bandwidth, not devices where the model barely fits.

## What stays exact?

Both paths use the **same packed INT4 transformer linear weights, embeddings and cache policy**. Only the final token selection changes:

- **Baseline:** Score every row of the BF16 output head with the specified FP32 reduction and choose the lowest token ID among tied winners.
- **CertHead:** Screen with INT8, then use that same BF16 head and FP32 reduction for every row that could win.

The goal is **no additional token changes from accelerating the head**. CertHead cannot recover accuracy lost when quantizing the body. In a separate replay, simulating 4-bit body weights changed 362 of 896 decisions even with the untouched head. That replay did not measure packed INT4 performance.

## How it works

1. Keep the original head. Build an INT8 copy and record how much each row changed.
2. Score every row cheaply. Compute an upper bound on its reference score, including quantization and rounding error.
3. Rescore the apparent winner at original precision. Discard a competitor only if its upper bound is **strictly below** that score. Keep possible ties.
4. Rescore the survivors and apply the reference tie rule. If more than one eighth of the vocabulary survives, run the dense scorer instead.

**Why start with INT8?** SmolLM2 needed only 2.54 rows rescored on average with INT8. A 4-bit *head proxy* forced dense fallback at all 384 positions. A packed INT6 proxy is a follow-up: it could cut proxy weight bytes by 25% versus INT8, but unpacking and extra rescoring could erase the gain. It would need its own validated bounds.

## Evidence so far: desktop CPU, FP32 body

| Model | INT8 alone: wrong winners | After rescoring | Head speedup | Full-loop throughput gain |
|---|---:|---:|---:|---:|
| Pythia-14M | 5 / 384 | 0 / 384 | 1.27× | 18.8% |
| SmolLM2-135M | 10 / 384 | 0 / 384 | 1.89× | 10.5% |
| Qwen2.5-0.5B | 0 / 128 | 0 / 128 | 1.82× | 9.3% |

Intel Core i7-13700K, one thread, batch one, 16 prompts per model, against our packed dense scorer. Full-loop timings include prompt processing but exclude loading and proxy construction. These small samples do not establish a model-size trend or predict edge throughput or energy use. [Full report](certified-greedy-report.md) · [Raw results](../experiments/certhead-results.json)

## What would be new?

[Mausberg’s GPU implementation](https://github.com/SamMausberg/verified-progress) already screens INT8 rows. [LeanSonic](https://github.com/tjm8874/LeanSonic/pull/327) already proves selection rules given valid bounds. Our goal is to prove that the **running CPU kernel computes valid bounds**, then measure whether that helps on a power-constrained device.

For every supported hidden vector and packed head, the emitted ID must match the [specified dense scorer](contract.md), including ties. Rattle’s [verified backend](https://github.com/anthropics/rattle/tree/main/rattle/compiler/backend/refinement) targets a modeled x86-64 Linux executable. The transformer, sampling, training and parity with arbitrary engines are outside the claim. ARM phones and GPUs would need separate implementations and verification.

## Build and benchmark plan

1. **Establish the edge baseline.** [Reproduce the desktop results](certified-greedy-report.md#reproduction), then run SmolLM2-135M and Qwen2.5-0.5B with a genuinely packed INT4 body and BF16 head on an x86-64 Linux edge device. Save dense token IDs and hidden vectors. Reserve held-out prompts.
2. **Fix the comparison.** Use identical body weights, inputs, cache settings and thread counts. Preserve shared embedding weights where tied. Enforce the FP32 reduction order, input domain and lowest-ID tie rule. Use the [C++ scorer](../experiments/certhead.cpp) as a test oracle, not trusted proof code.
3. **Prove the row bound.** Show that integer accumulation cannot overflow and the computed upper bound covers the reference FP32 score, including scale, norm and rounding errors. If this requires assuming the bound is valid, narrow the arithmetic first.
4. **Prove selection and fallback.** Validate proxy metadata, extend the row result to the whole scan and prove the optimized implementation matches the specification. Include [misleading candidates and all-zero input](../experiments/certhead.py#L63).
5. **Connect real generation.** Keep the head loaded in a standalone Rattle process. Send one hidden vector per step and return one ID. Keep foreign code outside the verified executable. Support dense and screened modes in the same runner.
6. **Measure on device.** Alternate paired runs at batch one against a tuned dense baseline. Match power settings and prompt and generation lengths. Include prompt processing, process communication and fallback. Report the four metrics below, plus startup cost, latency, rows rescored and fallback rate.
7. **Record the demo.** Show an INT8-only mistake, the exact rescore that corrects it and both paths generating the same sequence on device. Display the performance and memory trade-off alongside token agreement.

| Success metric | What to report for both paths |
|---|---|
| Greedy token agreement | Mismatches and first differing ID, if any, against the same INT4-body baseline |
| Throughput | End-to-end generated tokens per second and variation across paired runs |
| Energy | Joules per generated token over the same interval; identify the meter and distinguish CPU-package from whole-device energy |
| Peak RAM | Peak memory across the body and head processes, including retained weights, proxy and metadata, without double-counting shared pages |

**Nexus contribution:** Use a Nexus-connected coding agent during steps 3–4 to implement the arithmetic against the frozen contract and generate adversarial cases. Preserve a genuine failure, the fix and the passing rerun. Credit prior work and retain the redacted usage evidence required by the [buildathon rules](https://ultra-fast-buildathon.fireworks.ai/rules).

**Ship as a verified edge accelerator only if** the numerical proof checks without assuming its conclusion, every tested ID matches and end-to-end throughput improves by at least 5% on both target models within the device’s RAM budget. Claim energy savings only if measured joules per token decrease. If only the proof succeeds, present a verified reference implementation. If only the benchmark succeeds, present a tested prototype, not a guarantee.
