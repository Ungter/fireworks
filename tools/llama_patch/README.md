# CertHead screening patch for llama.cpp (roadmap step 6)

Pinned llama.cpp checkout: `e922afc6eaafefa3aafe1ef5a806643171b46841`.

What the patch does (enabled by `CERTHEAD_SCREEN=1`, default off = stock llama.cpp):

- `src/models/lfm3.cpp`: replaces `build_lora_mm(model.output, cur)` (the tied
  output head matmul) with a `ggml_custom_4d` op built by
  `certhead_screen_build(ctx0, cur, model.output)`.
- `src/certhead-screen.{h,cpp}`: reads the tied Q6_K head directly from the
  unchanged GGUF tensor (`token_embd.weight`, 128000 × 2048, 8 blocks of 256 per
  row, 210 B/block), builds the contract v2 INT6 proxy (limit 31) and per-row
  norms once, and for each hidden vector:
  1. quantizes with llama.cpp's `quantize_row_q8_K` and reconstructs
     `xhat = d*[b]*qs` (the vector the kernel actually multiplies);
  2. INT16-quantizes `xhat` (limit 16383) and computes the certified
     centre/radius/upper bound per row (contract v2 formulas, `SLACK`, `TINY`);
  3. rescores the seed and every survivor (`upper >= seedScore`, ascending ID)
     with llama.cpp's own `ggml_vec_dot_q6_K_q8_K` kernel;
  4. falls back to the full `ggml_vec_dot_q6_K_q8_K` scan when more than `v/8`
     rows survive;
  5. writes the logits row: the chosen token keeps its kernel score, all other
     entries are `-inf` (greedy samplers return the certified token).
- `src/CMakeLists.txt`: adds `certhead-screen.cpp` to `LLAMA_CORE_SOURCES`.

Apply and build:

```sh
git clone https://github.com/ggml-org/llama.cpp.git ~/llama.cpp
git -C ~/llama.cpp checkout e922afc6eaafefa3aafe1ef5a806643171b46841
python tools/apply_llama_patch.py --llama ~/llama.cpp
cmake -B ~/llama.cpp/build -G Ninja -DGGML_NATIVE=ON -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release \
      -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TESTS=OFF
cmake --build ~/llama.cpp/build --target llama-cli -j 24
```

`tools/llama_greedy.cpp` (linked against the patched libllama) prints the greedy
token IDs plus a `step0: best=… score=… finite=…` line: `finite=1` shows the
screening path ran (only the chosen token has a finite logit) and `score` equals
the dense run's logit for the same token.
