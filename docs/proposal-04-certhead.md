# CertHead · Quantize the search, not the decision

**Draft proposal 04 · Fireworks Ultra-fast Buildathon · Indie track**

**Pitch:** Speed up greedy decoding for **LiquidAI/LFM3-1.7B** on x86-64 Linux edge CPUs without changing the winning token. Prove the screening rule against a BF16 head, then integrate it with llama.cpp and certify decisions against the head already stored in a GGUF file.

**Status:** LFM3-1.7B is the target. Contract v2 (width 2,048, INT6, D ≤ 69) and the arithmetic and selection proofs cover it; the LFM3-1.7B baseline (FP32 body, tied BF16 head) replayed 384 positions with 0 decision errors and 0 bound violations, the official Q4_K_M GGUF's Q6_K head was screened against a NumPy emulation of llama.cpp's Q6_K×Q8_K kernel (0 violations on the same vectors, measured), and a patch on pinned llama.cpp screens that head in place: 16 prompts × 24 steps gave 384/384 tokens identical to stock llama.cpp, with 0 bound violations over 96 audited positions and noisy paired gains (median round +4.6%; peak RSS 1.944 → 2.204 GB). The Q6_K/Q8_K kernel bounds, the running-kernel proof, energy measurements and the multimodal check are open. The INT8 prototype matched the dense scorer at 896 desktop positions on three smaller models.

## Why LFM3 on the edge?

An offline assistant on a laptop handles one request at a time. It needs to reproduce saved greedy completions after a runtime update. Reading the entire vocabulary matrix for every token can be expensive, especially when the rest of the model uses lower-precision weights.

LFM3 mixes short convolutions with sliding-window and global attention. CertHead only needs the final hidden vector and the [bias-free linear output layer](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/f72dfe953f534820b0cbbbff63b003fd2d43ced5/modeling_lfm3.py). It does not need to change the layers that produced that vector.

The [LFM3-1.7B configuration](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/f72dfe953f534820b0cbbbff63b003fd2d43ced5/config.json) ties the output head to the input embeddings. A full scan of its **128,000 × 2,048** BF16 matrix reads **524.3 MB** of weights. A tightly packed INT6 proxy would read **196.6 MB** before metadata and rescoring. The original matrix stays resident, so the proxy costs at least that much extra RAM. These are calculated sizes, not measured traffic or speedups.

## What stays exact?

Compare each screened path with its **own dense scorer**. Within each pair, keep the body, embeddings, tokenizer, cache policy and inputs identical. Use greedy decoding without sampling, repetition penalties or other logit adjustments.

- **BF16 reference:** Use packed INT4 body linear weights and the tied BF16 embedding/head matrix. Compare a full scan with INT6 screening and BF16 rescoring. Both use the specified FP32 reduction and choose the lowest token ID on ties.
- **Native GGUF:** Use the same [official LFM3-1.7B Q4_K_M file](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/blob/cd0c74c575b5c416f3011b5b4c298077f26ca8c2/LFM3-1.7B-Q4_K_M.gguf) with screening off and on. Its output is tied to the Q6_K `token_embd.weight` tensor (215.0 MB), not a BF16 matrix. The reference is the full vocabulary scan in a pinned llama.cpp CPU build. A row-wise INT6 proxy and a Q6_K block are different representations.

The goal is **no additional token changes from accelerating the head**, not agreement between different checkpoints or quantizations. In a separate replay on the three earlier models, simulating 4-bit body weights changed 362 of 896 decisions even with the untouched head. That replay did not measure packed INT4 performance.

## How the BF16 reference path works

1. Keep the tied BF16 weights. Build a packed INT6 proxy with symmetric codes from −31 to 31. Store each row’s scale and norms, including the norm of its reconstruction error.
2. Quantize the final hidden vector to INT16 codes from −16,383 to 16,383. Compute an integer dot product per row and an upper bound on the dense score, including quantization and rounding error.
3. Rescore the apparent winner at original precision. Discard a competitor only if its upper bound is **strictly below** that score. Keep possible ties.
4. Rescore the survivors and apply the reference tie rule. If more than one eighth of the vocabulary survives, run the dense scorer instead.

**Why INT6?** At width 2,048, INT8 weights with the current activation range can produce a sum of `2,048 × 127 × 16,383 = 4,261,152,768`, beyond signed INT32. INT6 limits the absolute sum to `2,048 × 31 × 16,383 = 1,040,123,904`, which fits. It also cuts proxy weight bytes by 25% versus INT8. Going lower can erase the gain: an INT4 head proxy forced dense fallback at all 384 SmolLM2 positions. We still need to measure INT6 unpacking, rescoring and fallback on LFM3.

## Earlier evidence: INT8 proxy, desktop CPU, FP32 body

| Model | INT8 alone: wrong winners | After rescoring | Head speedup | Full-loop throughput gain |
|---|---:|---:|---:|---:|
| Pythia-14M | 5 / 384 | 0 / 384 | 1.27× | 18.8% |
| SmolLM2-135M | 10 / 384 | 0 / 384 | 1.89× | 10.5% |
| Qwen2.5-0.5B | 0 / 128 | 0 / 128 | 1.82× | 9.3% |

Intel Core i7-13700K, one thread, batch one, 16 prompts per model, against our packed dense scorer. Full-loop timings include prompt processing but exclude loading and proxy construction. These small samples do not establish a model-size trend or predict edge throughput or energy use. [Full report](certified-greedy-report.md) · [Raw results](../experiments/certhead-results.json)

## What would be new?

[Mausberg’s GPU implementation](https://github.com/SamMausberg/verified-progress) already screens INT8 rows. [LeanSonic](https://github.com/tjm8874/LeanSonic/pull/327) already proves selection rules given valid bounds. Our goal is to prove that the **running CPU kernel computes valid bounds**, then measure whether that helps on a power-constrained device.

For every supported hidden vector and packed head, the emitted ID must match the specified dense scorer, including ties. The [frozen v1 contract](contract.md) describes the smaller prototype; the LFM3 extension must preserve its FP32 FMA order and tie rule. Rattle’s [verified backend](https://github.com/anthropics/rattle/tree/main/rattle/compiler/backend/refinement) targets a modeled x86-64 Linux executable. The model body, sampling, training and parity with arbitrary engines are outside the claim. ARM phones and GPUs would need separate implementations and verification.

## Roadmap and benchmarks

1. **Establish the LFM3 baseline.** Pin the LFM3-1.7B text checkpoint and run the packed INT4 body with its tied BF16 head on an x86-64 Linux edge device. Save final hidden vectors and dense token IDs. Reserve held-out prompts. Keep the [desktop runs](certified-greedy-report.md#reproduction) as regression checks.
2. **Extend the contract.** Specify width 2,048, INT6 packing and decoding, and the 64-block FP32 reduction. Match inputs, body weights, cache settings and thread counts. Extend the [C++ scorer](../experiments/certhead.cpp) for replay as a test oracle, not trusted proof code.
3. **Prove the row bound.** Check INT32 accumulation, width-2,048 norms and the depth-69 FMA error bound. Prove that the running kernel computes valid upper bounds, including scale, norm and rounding errors.
4. **Connect selection and fallback.** Validate packed codes and metadata, connect floating-point comparisons to the proved selection rule and prove the complete scan matches the dense scorer. Include extreme codes, ties, [misleading candidates and all-zero input](../experiments/certhead.py#L63).
5. **Connect real generation.** Keep the head loaded in a standalone Rattle process. Send one hidden vector per step and return one ID. Keep foreign code outside the verified executable. Support dense and screened modes in the same runner.
6. **Integrate certified Q6_K screening into llama.cpp.** Load the official GGUF unchanged. Read the tied head directly, validate its block layout and derive bounds for the pinned CPU kernel’s activation quantization and dot products. Rescore survivors with that same kernel; use its full scan for fallback. Do not substitute a BF16 head or require model conversion. Check every bound and greedy ID against stock llama.cpp on saved vectors and held-out prompts.
7. **Measure on device.** Run paired batch-one trials for both paths, including stock llama.cpp versus screening on the same GGUF. Match power settings, threads, prompts and generation lengths. Include prompt processing, communication and fallback. Report the metrics below separately for each pair, plus startup cost, latency, rows rescored and fallback rate.
8. **Record the demo.** Show stock and screened llama.cpp generating the same sequence from the same file. Show a proxy mistake corrected by rescoring, labeling any constructed example. Display the performance and memory trade-off alongside token agreement.

**Multimodal check:** Replay transcription and visual Q&A prompts on [LFM3-Omni-2B](https://docs.liquid.ai/lfm/models/lfm3-omni-2b) with greedy text output. Compare against Omni’s own dense text head. The audio and vision encoders and sampled speech output are outside the certificate.

| Success metric | What to report for both paths |
|---|---|
| Greedy token agreement | Mismatches and first differing ID, if any, against the matching dense scorer for each path |
| Throughput | End-to-end generated tokens per second and variation across paired runs |
| Energy | Joules per generated token over the same interval; identify the meter and distinguish CPU-package from whole-device energy |
| Peak RAM | Peak memory across the body and head processes, including retained weights, proxy and metadata, without double-counting shared pages |

**Nexus contribution:** Use a Nexus-connected coding agent during steps 3–4 to implement the arithmetic against the extended contract and generate adversarial cases. Preserve a genuine failure, the fix and the passing rerun. Credit prior work and retain the redacted usage evidence required by the [buildathon rules](https://ultra-fast-buildathon.fireworks.ai/rules).

**Ship a path as a verified edge accelerator only if** its numerical proof checks without assuming its conclusion, every tested ID matches and end-to-end throughput improves by at least 5% on LFM3-1.7B within the device’s RAM budget. For GGUF, measure that gain against stock llama.cpp on the same file, not the BF16 baseline. Claim energy savings only if measured joules per token decrease. If only the proof succeeds, present a verified reference implementation. If only the benchmark succeeds, present a tested prototype, not a guarantee.
