// Greedy decoding with stock llama.cpp (roadmap step 6).
//
// Loads the official GGUF unchanged through the pinned llama.cpp checkout and
// reports, for each prompt, the token IDs and the logits argmax of each greedy
// step (temperature 0, no samplers). Built against the pinned checkout:
//   g++ -O2 -std=c++17 tools/llama_greedy.cpp -I$LLAMA/include -I$LLAMA/ggml/include \
//       -L$LLAMA/build/bin -lllama -lggml -lggml-base -lggml-cpu -Wl,-rpath,$LLAMA/build/bin \
//       -o build/llama_greedy
//
// Usage: llama_greedy <model.gguf> <steps> <prompt> [<prompt> ...]
#include "llama.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s model.gguf steps prompt...\n", argv[0]);
        return 1;
    }
    const int steps = atoi(argv[2]);
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) {
        fprintf(stderr, "failed to load %s\n", argv[1]);
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 1024;
    cp.n_batch = 1024;
    cp.n_threads = 24;
    cp.n_threads_batch = 24;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) {
        fprintf(stderr, "failed to create context\n");
        return 1;
    }
    for (int pi = 3; pi < argc; pi++) {
        const char * prompt = argv[pi];
        std::vector<llama_token> toks(1024);
        int n = llama_tokenize(vocab, prompt, (int) strlen(prompt), toks.data(), (int) toks.size(), true, true);
        if (n < 0) {
            toks.resize(-n);
            n = llama_tokenize(vocab, prompt, (int) strlen(prompt), toks.data(), (int) toks.size(), true, true);
        }
        toks.resize(n);
        llama_memory_clear(llama_get_memory(ctx), true);
        printf("prompt %d ids:", pi - 3);
        for (auto t : toks) printf(" %d", (int) t);
        printf("\ntokens:");
        if (llama_decode(ctx, llama_batch_get_one(toks.data(), (int) toks.size())) != 0) {
            fprintf(stderr, "decode failed\n");
            return 1;
        }
        int step0_best = -1;
        int step0_finite = -1;
        float step0_score = 0.0f;
        for (int s = 0; s < steps; s++) {
            const float * logits = llama_get_logits_ith(ctx, -1);
            int best = 0;
            for (int i = 1; i < n_vocab; i++) {
                if (logits[i] > logits[best]) best = i;
            }
            if (s == 0) {
                step0_best = best;
                step0_score = logits[best];
                step0_finite = 0;
                for (int i = 0; i < n_vocab; i++) {
                    if (logits[i] > -1e30f) step0_finite++;
                }
            }
            printf(" %d", best);
            if (s + 1 < steps) {
                llama_token tok = best;
                if (llama_decode(ctx, llama_batch_get_one(&tok, 1)) != 0) {
                    fprintf(stderr, "decode failed\n");
                    return 1;
                }
            }
        }
        printf("\nstep0: best=%d score=%.7f finite=%d\n", step0_best, (double) step0_score, step0_finite);
        fflush(stdout);
    }
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
