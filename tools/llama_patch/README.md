# CertHead screening patch for llama.cpp (roadmap step 6)

Pinned llama.cpp checkout: `e922afc6eaafefa3aafe1ef5a806643171b46841`.

What the patch does (enabled by `CERTHEAD_SCREEN=1` — the exact value `1`, default
off = stock llama.cpp):

- `src/models/lfm3.cpp`: replaces `build_lora_mm(model.output, cur)` (the tied
  output head matmul) with a `ggml_custom_4d` op built by
  `certhead_screen_build(ctx0, cur, model.output, &model.certhead_state)`, only when:
  no LoRA adapters are active, the head has no weight/input scale and no Hadamard
  rotation, and the tensors pass `certhead_screen_supported` (contiguous host Q6_K
  head, F32 contiguous hidden, matching widths, `ne[0] % 256 == 0`). Otherwise the
  stock `build_lora_mm` runs.
- `src/llama-model.h`: `mutable std::shared_ptr<void> certhead_state;` — the
  screening state is owned by the model, created once under a mutex and freed when
  the model is destroyed (no process-wide cache keyed by addresses).
- `src/certhead-screen.{h,cpp}`: reads the tied Q6_K head directly from the
  unchanged GGUF tensor (`token_embd.weight`, 128000 × 2048, 8 blocks of 256 per
  row, 210 B/block), builds the contract v2 INT6 proxy (limit 31) and per-row norms
  once (returns nullptr / falls back to the dense head when the head has non-finite
  values or the slot belongs to a different buffer), and for each hidden vector:
  1. quantizes with llama.cpp's `quantize_row_q8_K` and reconstructs
     `xhat = d*[b]*qs` (the vector the kernel actually multiplies);
  2. INT16-quantizes `xhat` (limit 16383) and computes the certified
     centre/radius/upper bound per row (contract v2 formulas, `SLACK`, `TINY`);
  3. rescores the seed and every survivor (`upper >= seedScore`, ascending ID)
     with llama.cpp's own `ggml_vec_dot_q6_K_q8_K` kernel (the seed's score is
     reused, not recomputed);
  4. falls back to the full `ggml_vec_dot_q6_K_q8_K` scan from row 0 (lowest ID on
     ties) when more than `v/8` rows survive; non-finite inputs abort explicitly
     (no nonfinite-to-int casts, no stale q8 buffer);
  5. writes the logits row: the chosen token keeps its kernel score, all other
     entries are `-inf`. Idle workers (`ith >= n_tokens`) return before allocating
     their scratch. `CERTHEAD_AUDIT=1` audits every row per decoded token and
     prints `seed, pick, dense, pickok, survivors, fallback, violations, maxratio`.
- `src/llama-sampler.cpp`: `llama_sampler_sample` inspects the logits row; when it
  is winner-only (exactly one finite entry — the CertHead output) only a pure
  `greedy` sampler (or a chain of `greedy` samplers) is accepted, anything else
  throws. The check is data-driven, so it only applies to screened rows.
- `src/CMakeLists.txt`: adds `certhead-screen.cpp` to `LLAMA_CORE_SOURCES`.
- `tools/llama_patch/test_screen_op.cpp`: regression test for the op (dense
  fallback with a nonzero seed, tie on the survivor path, per-model state slots).

Apply and build:

```sh
git clone https://github.com/ggml-org/llama.cpp.git ~/llama.cpp
git -C ~/llama.cpp checkout e922afc6eaafefa3aafe1ef5a806643171b46841
python tools/apply_llama_patch.py --llama ~/llama.cpp    # verifies HEAD == the pin
cmake -S ~/llama.cpp -B ~/llama.cpp/build -G Ninja -DGGML_NATIVE=ON -DLLAMA_CURL=OFF \
      -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TESTS=OFF
cmake --build ~/llama.cpp/build --target llama-cli -j 24
```

`tools/llama_greedy.cpp` (linked against the patched libllama) prints the greedy
token IDs plus a `step0: best=… score=… finite=…` line: `finite=1` shows the
screening path ran (only the chosen token has a finite logit) and `score` equals
the dense run's logit for the same token. `CERTHEAD_DEBUG=1` prints why a head was
rejected; `CERTHEAD_AUDIT=1` audits every row per decoded token.
