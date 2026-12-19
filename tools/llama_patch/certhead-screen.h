// CertHead certified screening for llama.cpp's LFM3 output head (roadmap step 6).
//
// Patch for the pinned llama.cpp checkout e922afc6eaafefa3aafe1ef5a806643171b46841.
// Enabled by the environment variable CERTHEAD_SCREEN=1. When enabled the LFM3
// graph replaces `build_lora_mm(model.output, cur)` with a custom op that reads
// the tied Q6_K head directly (unchanged GGUF), screens with the contract v2 INT6
// proxy, rescores the survivors with llama.cpp's own Q6_K x Q8_K kernel and falls
// back to its full scan when more than v/8 rows survive.
//
// The certificate is computed on the Q8_K-reconstructed input xhat = d*[b]*qs —
// the vector the kernel actually multiplies by the dequantized weights.
#pragma once

struct ggml_context;
struct ggml_tensor;

// true when CERTHEAD_SCREEN is set in the environment (read once)
bool certhead_screen_enabled();

// Build the screening output tensor [n_vocab, n_tokens] for the hidden state
// `hidden` [n_embd, n_tokens] and the tied head tensor `head` [n_embd, n_vocab].
struct ggml_tensor * certhead_screen_build(struct ggml_context * ctx0,
                                           struct ggml_tensor * hidden,
                                           struct ggml_tensor * head);
