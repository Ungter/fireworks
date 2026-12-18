# CertHead · Faster greedy decoding without changing the winning token

**Draft proposal 04 · Fireworks Ultra-fast Buildathon · Indie track**

**Pitch:** Use an INT8 copy of a language model’s output layer to skip work. Prove in Rattle that every skipped token would have lost to the original CPU scorer.

**Status:** A C++ prototype runs on three public models. Its decisions matched the reference in all 896 tested positions. The Rattle implementation, machine-checked guarantee and integrated speed target are proposed, not yet demonstrated.

## Who needs it?

A developer runs a local coding model in CI and compares its output with saved token sequences. They want faster runs without having to investigate whether a changed answer came from their code or the inference optimization. CertHead would replace just the step that chooses the next token, leaving the transformer and its cache untouched.

Start with **SmolLM2-135M**. Its output head scores 49,152 possible tokens per step. In our experiment, the INT8 screen still read every row, but only **2.54 rows on average** needed rescoring at the original precision.

## How it works

1. Keep the original weights. Build a smaller INT8 copy and record how much each row changed.
2. Score every token cheaply. Compute an upper bound on what the original scorer could return for each one, including rounding error.
3. Rescore the apparent winner with the original weights. Discard a competitor only if its upper bound is **strictly below** that score. Keep possible ties.
4. Rescore the survivors and return the lowest token ID among equal winners. If too many rows survive, run the original dense scorer instead.

This trades extra memory for less data read per decision. It is **not lossless INT8 compression of the full model**. Changing the transformer’s weights can change the input to CertHead. In our 4-bit body experiment, even the original output head changed its decision at 362 of 896 positions.

## Evidence so far

| Model | INT8 alone: wrong winners | After rescoring | Head speedup | Full-loop throughput gain |
|---|---:|---:|---:|---:|
| Pythia-14M | 5 / 384 | 0 / 384 | 1.27× | 18.8% |
| SmolLM2-135M | 10 / 384 | 0 / 384 | 1.89× | 10.5% |
| Qwen2.5-0.5B | 0 / 128 | 0 / 128 | 1.82× | 9.3% |

Single CPU thread, batch one, 16 prompts per model, against our packed dense scorer. The full loop included prompt processing but excluded loading and proxy construction. SmolLM2 needed about 30 MB extra for the proxy and metadata. These are small-sample measurements, not projected Rattle performance. [Full report](certified-greedy-report.md) · [Raw results](experiments/certhead-results.json)

## What would be new?

[Mausberg’s implementation](https://github.com/SamMausberg/verified-progress) already screens INT8 rows. [LeanSonic](https://github.com/tjm8874/LeanSonic/pull/327) already proves selection rules given valid bounds. Our goal is to prove that the **running CPU kernel computes valid bounds**, not assume them.

For a supported hidden vector and packed weights, every ID CertHead emits must equal the ID from a specified dense FP32 reduction, including tie-breaking. Rattle’s [verified backend](https://github.com/anthropics/rattle/tree/main/rattle/compiler/backend/refinement) can carry that contract to a modeled x86-64 Linux executable. The surrounding PyTorch model, GPU execution, sampling, training and parity with arbitrary inference engines are outside the claim.

## Initial step-by-step plan

1. **Reproduce the baseline.** Follow the [reproduction commands](certified-greedy-report.md#reproduction). Run `bench --test-only`, then `bench --download --model HuggingFaceTB/SmolLM2-135M`. Save the reference token IDs and a small set of hidden vectors for repeatable comparisons. Reserve new prompts for the final benchmark.
2. **Freeze the contract.** Specify SmolLM2’s BF16 rows, 576-element FP32 input, exact multiply-add and reduction order, lowest-ID ties and supported numeric range. Reject unsupported inputs. Use [the C++ scorer](experiments/certhead.cpp) as a test oracle, not as trusted proof code.
3. **Test the hardest proof first.** Build Rattle on x86-64 Linux. Prove for one row that the actual integer accumulation cannot overflow and that its computed upper bound covers the reference FP32 score. Include scale, norm and rounding errors. If this requires assuming the bound is correct, stop and narrow the arithmetic before building the rest.
4. **Prove selection and fallback.** Derive or validate proxy metadata from the original rows. Extend the one-row result to the vocabulary scan, ties, rescoring and dense fallback. Prove the optimized vector implementation matches the specification. Test against [the existing fixtures](experiments/certhead.py#L63), including 32 misleading candidates and all-zero input.
5. **Connect it to real generation.** Keep the weights loaded in a standalone Rattle process. Send one hidden vector per step and return one token ID. Keep foreign code outside the verified executable. Add dense and screened modes to the same runner so users can compare output and performance.
6. **Benchmark and decide.** Repeat on SmolLM2 and Qwen2.5 with held-out prompts. Include process communication and fallback in throughput. Report startup cost, peak memory, latency, rows rescored and the first differing ID, if any. Compare against a tuned dense implementation with matched semantics.
7. **Record the demo.** Show a fixed top-32 shortlist losing the correct token. Run CertHead on the same input, then generate real text with both paths. Display token agreement, throughput and extra memory together. Show what fails when the proof’s tie condition is deliberately weakened.

**Nexus contribution:** Use a Nexus-connected coding agent during steps 3–4 to implement the arithmetic against the frozen contract and generate adversarial cases. Preserve a genuine failure, the fix and the passing rerun. Credit prior work and retain the redacted usage evidence required by the [buildathon rules](https://ultra-fast-buildathon.fireworks.ai/rules).

**Ship as a verified accelerator only if** the numerical proof checks without assuming its conclusion, every tested ID matches, and end-to-end throughput improves by at least 5% on both target models. If only the proof succeeds, present a verified reference implementation. If only the benchmark succeeds, present a tested prototype, not a guarantee.
