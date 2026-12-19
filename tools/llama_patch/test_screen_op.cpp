// Regression test for the CertHead screening custom op (tools/llama_patch).
//
// Builds tiny synthetic Q6_K heads and runs certhead_screen_build through a CPU
// ggml graph:
//   case 1 (dense fallback, nonzero seed): v=16, d=2048, x=e0, rows 3,5,9 have
//          w[0]=31, all else zero -> survivors 3 > v/8 -> fallback; dense argmax 3
//          (lowest ID of the tie); the op must return row 3, not row 0.
//   case 2 (tie, survivor path): rows 0 and 1 have w[0]=31 -> seed 0, dense 0.
//   case 3 (unsampled row changes at the same addresses): two heads at the same
//          tensor address with different contents get separate states (per-model
//          slot ownership, no address-keyed cache).
//
// Build (from the repo root, against the patched checkout):
//   g++ -O2 -std=c++17 tools/llama_patch/test_screen_op.cpp \
//       ~/llama.cpp/src/certhead-screen.cpp \
//       -I~/llama.cpp/include -I~/llama.cpp/ggml/include -I~/llama.cpp/src \
//       -L~/llama.cpp/build/bin -lllama -lggml -lggml-base -lggml-cpu \
//       -Wl,-rpath,$HOME/llama.cpp/build/bin -o build/test_screen_op
#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-backend.h"
#include "certhead-screen.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

static constexpr int64_t QK_K = 256;
static constexpr int64_t BLOCK = 210;

static void pack_block(uint8_t * blk, const int8_t * q6) {
    std::memset(blk, 0, BLOCK);
    uint8_t * ql = blk;
    uint8_t * qh = blk + 128;
    int8_t * sc = (int8_t *) (blk + 192);
    int u[256];
    for (int j = 0; j < 256; j++) u[j] = (int) q6[j] + 32;
    for (int n = 0; n < 2; n++) {
        for (int l = 0; l < 32; l++) {
            const int base = n * 128;
            const int q1 = u[base + l], q2 = u[base + l + 32], q3 = u[base + l + 64], q4 = u[base + l + 96];
            ql[n * 64 + l] = (uint8_t) ((q1 & 0xF) | ((q3 & 0xF) << 4));
            ql[n * 64 + l + 32] = (uint8_t) ((q2 & 0xF) | ((q4 & 0xF) << 4));
            qh[n * 32 + l] = (uint8_t) (((q1 >> 4) & 3) | (((q2 >> 4) & 3) << 2) | (((q3 >> 4) & 3) << 4) | (((q4 >> 4) & 3) << 6));
        }
    }
    for (int g = 0; g < 16; g++) sc[g] = 1;
    const uint16_t d = 0x3C00;  // fp16 1.0
    std::memcpy(blk + 208, &d, 2);
}

// Build a v x d Q6_K head where row r has code 31 at position 0 (if in rows) and 0 elsewhere.
static void fill_head(uint8_t * data, int64_t v, int64_t d, const std::vector<int64_t> & rows) {
    const int64_t nb = d / QK_K;
    std::memset(data, 0, (size_t) v * nb * BLOCK);
    for (int64_t r = 0; r < v; r++) {
        int8_t q6[256] = {0};
        for (int64_t x : rows) if (x == r) q6[0] = 31;
        pack_block(data + (size_t) r * nb * BLOCK, q6);
        for (int64_t b = 1; b < nb; b++) {
            int8_t z[256] = {0};
            pack_block(data + ((size_t) r * nb + b) * BLOCK, z);
        }
    }
}

// Run the op on (head data, hidden vector) and return the index of the single finite logit.
static int run_op(uint8_t * head_data, int64_t v, int64_t d, const std::vector<float> & x, std::shared_ptr<void> & slot) {
    ggml_backend_t backend = ggml_backend_cpu_init();
    ggml_init_params hp = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(hp);
    ggml_tensor * head = ggml_new_tensor_2d(ctx, GGML_TYPE_Q6_K, d, v);
    ggml_tensor * hidden = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d, 1);
    ggml_backend_buffer_t hbuf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    (void) hbuf;
    std::memcpy(head->data, head_data, (size_t) v * (d / QK_K) * BLOCK);
    std::memcpy(hidden->data, x.data(), (size_t) d * sizeof(float));
    ggml_tensor * out = certhead_screen_build(ctx, hidden, head, &slot);
    if (out == nullptr) {
        ggml_free(ctx);
        ggml_backend_free(backend);
        return -2;
    }
    // the op's output tensor is created after the ctx allocation: give it a buffer
    ggml_backend_buffer_t obuf = ggml_backend_alloc_buffer(backend, ggml_nbytes(out));
    ggml_backend_tensor_alloc(obuf, out, ggml_backend_buffer_get_base(obuf));
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_backend_graph_compute(backend, gf);
    const float * row = (const float *) out->data;
    int pick = -1, finite = 0;
    for (int64_t i = 0; i < v; i++) {
        if (row[i] > -1e30f) {
            finite++;
            pick = (int) i;
        }
    }
    ggml_free(ctx);
    ggml_backend_free(backend);
    if (finite != 1) return -3;
    return pick;
}

int main() {
    const int64_t v = 16, d = 2048;
    std::vector<float> x((size_t) d, 0.0f);
    x[0] = 1.0f;
    std::vector<uint8_t> head((size_t) v * (d / QK_K) * BLOCK);
    int fails = 0;

    // case 1: dense fallback with a nonzero seed -> must return row 3
    fill_head(head.data(), v, d, {3, 5, 9});
    std::shared_ptr<void> slot1;
    int p1 = run_op(head.data(), v, d, x, slot1);
    printf("case 1 (fallback, seed 3): pick=%d expected=3\n", p1);
    if (p1 != 3) fails++;

    // case 2: tie on the survivor path (rows 0 and 1) -> lowest ID 0
    fill_head(head.data(), v, d, {0, 1});
    std::shared_ptr<void> slot2;
    int p2 = run_op(head.data(), v, d, x, slot2);
    printf("case 2 (tie 0/1): pick=%d expected=0\n", p2);
    if (p2 != 0) fails++;

    // case 3: same tensor/data address, different head contents, separate model slots
    // (a new model owns a fresh slot; the old model's state is untouched)
    fill_head(head.data(), v, d, {0, 1});
    std::shared_ptr<void> slot3;
    int p3a = run_op(head.data(), v, d, x, slot3);
    fill_head(head.data(), v, d, {3, 5, 9});
    std::shared_ptr<void> slot4;
    int p3b = run_op(head.data(), v, d, x, slot4);
    int p3c = run_op(head.data(), v, d, x, slot3);  // old slot with a different buffer: refused
    printf("case 3 (same address, new model slot): first=%d second=%d old-slot-other-buffer=%d\n", p3a, p3b, p3c);
    if (p3a != 0 || p3b != 3 || p3c != -2) fails++;

    printf(fails == 0 ? "SCREEN OP TEST PASS\n" : "SCREEN OP TEST FAIL\n");
    return fails == 0 ? 0 : 1;
}
