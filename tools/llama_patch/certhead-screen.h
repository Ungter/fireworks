// CertHead certified screening for llama.cpp's LFM3 output head (roadmap step 6).
//
// Patch for the pinned llama.cpp checkout e922afc6eaafefa3aafe1ef5a806643171b46841.
// Enabled by the environment variable CERTHEAD_SCREEN=1 (exact value "1"). When
// enabled the LFM3 graph replaces `build_lora_mm(model.output, cur)` with a custom
// op that reads the tied Q6_K head directly (unchanged GGUF), screens with the
// contract v2 INT6 proxy, rescores the survivors with llama.cpp's own Q6_K x Q8_K
// kernel and falls back to its full scan when more than v/8 rows survive.
//
// The certificate is computed on the Q8_K-reconstructed input xhat = d*[b]*qs —
// the vector the kernel actually multiplies by the dequantized weights.
//
// Greedy only: the logits row is the winner's kernel score with -inf elsewhere, so
// only greedy-equivalent sampler chains are supported (llama-sampler.cpp rejects
// anything else while CERTHEAD_SCREEN=1).
#pragma once

#include <cstdint>

struct ggml_context;
struct ggml_tensor;

// true when CERTHEAD_SCREEN is exactly "1" (read once)
bool certhead_screen_enabled();

// true when the head/hidden tensors are a supported contiguous host Q6_K head and
// F32 hidden state with matching widths
bool certhead_screen_supported(const struct ggml_tensor * head, const struct ggml_tensor * hidden);

// Build the screening output tensor [n_vocab, n_tokens] for the hidden state
// `hidden` [n_embd, n_tokens] and the tied head tensor `head` [n_embd, n_vocab].
// `model_slot` points to the owning model's shared_ptr slot: the screening state is
// created once there, lives exactly as long as that model and is freed with it
// (no process-wide cache keyed by addresses). Returns nullptr when the tensors or
// the head values are not supported; the caller must then fall back to
// build_lora_mm.
struct ggml_tensor * certhead_screen_build(struct ggml_context * ctx0,
                                           struct ggml_tensor * hidden,
                                           struct ggml_tensor * head,
                                           void * model_slot);
