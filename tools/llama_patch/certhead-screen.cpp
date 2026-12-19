// CertHead certified screening for llama.cpp's LFM3 output head (roadmap step 6).
// See certhead-screen.h for the contract of this file.
#include "certhead-screen.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <vector>

// Pinned llama.cpp CPU kernels (ggml/src/ggml-cpu/quants.h, extern "C").
extern "C" void quantize_row_q8_K(const float * x, void * y, int64_t k);
extern "C" void ggml_vec_dot_q6_K_q8_K(int n, float * s, size_t bs, const void * vx, size_t bx,
                                       const void * vy, size_t by, int nrc);

namespace {

constexpr int64_t QK_K = 256;
constexpr int64_t BLOCK_Q6_K = 210;  // ql[128] + qh[64] + scales[16] + d[2]
constexpr int64_t BLOCK_Q8_K = 292;  // float d + int8 qs[256] + int16 bsums[16]
constexpr double SLACK = 1.0000000001;
constexpr double TINY = 1e-19;
constexpr int64_t X_LIMIT = 16383;
constexpr int64_t W_LIMIT = 31;

struct certhead_q8_K {
    float d;
    int8_t qs[QK_K];
    int16_t bsums[QK_K / 16];
};

// Immutable after construction; one instance per (head tensor, data pointer, shape).
struct certhead_state {
    const uint8_t * blocks = nullptr;
    int64_t v = 0;
    int64_t d = 0;
    int64_t nb = 0;
    double gamma = 0.0;
    std::vector<int8_t> qw;   // INT6 proxy codes, v*d
    std::vector<float> sw;    // per-row proxy scale
    std::vector<double> ow;   // ||w|| * SLACK
    std::vector<double> aw;   // ||what|| * SLACK
    std::vector<double> ew;   // ||w - what|| * SLACK
};

struct certhead_key {
    const ggml_tensor * head;
    const void * data;
    int64_t v;
    int64_t d;
    uint64_t sample;
    bool operator<(const certhead_key & o) const {
        if (head != o.head) return head < o.head;
        if (data != o.data) return data < o.data;
        if (v != o.v) return v < o.v;
        if (d != o.d) return d < o.d;
        return sample < o.sample;
    }
};

// FNV-1a over 64 sampled 32-byte chunks of the head data: distinguishes a new
// model whose mmap lands on a freed address from the model that used it before.
uint64_t sample_hash(const ggml_tensor * head) {
    const uint8_t * p = (const uint8_t *) head->data;
    const size_t nbytes = ggml_nbytes(head);
    uint64_t h = 146959810393466560ULL;
    if (p == nullptr || nbytes < 32) return h;
    const size_t chunks = 64;
    for (size_t i = 0; i < chunks; i++) {
        const size_t off = (nbytes - 32) * i / (chunks - 1);
        for (size_t k = 0; k < 32; k++) {
            h ^= (uint64_t) p[off + k];
            h *= 1099511628211ULL;
        }
    }
    return h;
}

std::unique_ptr<certhead_state> make_state(const ggml_tensor * head) {
    auto st = std::make_unique<certhead_state>();
    st->v = head->ne[1];
    st->d = head->ne[0];
    st->nb = st->d / QK_K;
    st->blocks = (const uint8_t *) head->data;
    const int64_t v = st->v, d = st->d, nb = st->nb;
    st->qw.assign((size_t) v * d, 0);
    st->sw.assign((size_t) v, 1.0f);
    st->ow.assign((size_t) v, 0.0);
    st->aw.assign((size_t) v, 0.0);
    st->ew.assign((size_t) v, 0.0);
    std::vector<float> w((size_t) d);
    for (int64_t r = 0; r < v; r++) {
        // dequantize row r with llama.cpp's Q6_K layout (dequantize_row_q6_K)
        for (int64_t b = 0; b < nb; b++) {
            const uint8_t * blk = st->blocks + ((size_t) r * nb + b) * BLOCK_Q6_K;
            const uint8_t * ql = blk;
            const uint8_t * qh = blk + 128;
            const int8_t * sc = (const int8_t *) (blk + 192);
            uint16_t dbits = 0;
            std::memcpy(&dbits, blk + 208, sizeof(dbits));
            const float dscale = ggml_fp16_to_fp32(dbits);
            float * wb = w.data() + b * QK_K;
            for (int n = 0; n < 2; n++) {
                for (int l = 0; l < 32; l++) {
                    const int is = l / 16;
                    const int q1 = (int) ((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                    const int q2 = (int) ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                    const int q3 = (int) ((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                    const int q4 = (int) ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                    wb[l + 0]  = dscale * sc[is + 0] * q1;
                    wb[l + 32] = dscale * sc[is + 2] * q2;
                    wb[l + 64] = dscale * sc[is + 4] * q3;
                    wb[l + 96] = dscale * sc[is + 6] * q4;
                }
                wb += 128;
                ql += 64;
                qh += 32;
                sc += 8;
            }
        }
        double peak = 0.0;
        for (int64_t j = 0; j < d; j++) {
            const double a = std::fabs((double) w[j]);
            if (a > peak) peak = a;
        }
        const float s = peak > 0.0 ? (float) (peak / (double) W_LIMIT) : 1.0f;
        double so = 0.0, sa = 0.0, se = 0.0;
        int8_t * qrow = st->qw.data() + (size_t) r * d;
        for (int64_t j = 0; j < d; j++) {
            const double x = (double) w[j];
            double q = std::nearbyint(x / (double) s);
            if (q > (double) W_LIMIT) q = (double) W_LIMIT;
            if (q < -(double) W_LIMIT) q = -(double) W_LIMIT;
            qrow[j] = (int8_t) q;
            const double xh = (double) s * q;
            const double df = x - xh;
            so += x * x;
            sa += xh * xh;
            se += df * df;
        }
        st->sw[r] = s;
        st->ow[r] = std::sqrt(so) * SLACK;
        st->aw[r] = std::sqrt(sa) * SLACK;
        st->ew[r] = std::sqrt(se) * SLACK;
    }
    const double gu = (double) (d / 32 + 5) * std::ldexp(1.0, -24);
    st->gamma = gu / (1.0 - gu);
    return st;
}

// One immutable state per (head tensor, data pointer, shape); created once under a
// mutex and kept alive for the process lifetime so every live graph points at the
// state that belongs to its own head (no shared mutable static, no address reuse).
const certhead_state * state_for(const ggml_tensor * head) {
    static std::mutex mtx;
    static std::map<certhead_key, std::unique_ptr<certhead_state>> states;
    const certhead_key key{ head, head->data, head->ne[1], head->ne[0], sample_hash(head) };
    std::lock_guard<std::mutex> lock(mtx);
    auto it = states.find(key);
    if (it == states.end()) {
        it = states.emplace(key, make_state(head)).first;
    }
    return it->second.get();
}

void certhead_screen_op(struct ggml_tensor * dst, int ith, int nth, void * userdata) {
    const certhead_state & st = *(const certhead_state *) userdata;
    const ggml_tensor * a = dst->src[0];
    const int64_t v = st.v, d = st.d, nb = st.nb;
    const int64_t n_tokens = dst->ne[1];
    if (ith >= n_tokens) {
        return;  // idle worker: do not allocate the per-token scratch
    }
    if (a->data == nullptr || a->buffer == nullptr || !ggml_backend_buffer_is_host(a->buffer)) {
        GGML_ABORT("certhead: hidden state is not host memory");
    }
    static const bool audit = std::getenv("CERTHEAD_AUDIT") != nullptr;
    std::vector<uint8_t> q8buf((size_t) nb * BLOCK_Q8_K);
    std::vector<float> xhat((size_t) d);
    std::vector<int16_t> qx((size_t) d);
    std::vector<double> upper((size_t) v);
    std::vector<double> center((size_t) v);
    std::vector<double> radius((size_t) v);
    for (int64_t t = ith; t < n_tokens; t += nth) {
        const float * x = (const float *) ((const char *) a->data + (size_t) t * a->nb[1]);
        float * out = (float *) ((char *) dst->data + (size_t) t * dst->nb[1]);
        auto dot = [&](int64_t i) -> float {
            float s = 0.0f;
            ggml_vec_dot_q6_K_q8_K((int) d, &s, 0, st.blocks + (size_t) i * nb * BLOCK_Q6_K, 0, q8buf.data(), 0, 1);
            return s;
        };
        bool finite = true;
        for (int64_t j = 0; j < d; j++) {
            if (!std::isfinite(x[j])) {
                finite = false;
                break;
            }
        }
        // 1. Q8_K quantization (llama.cpp's kernel) and the reconstructed input xhat
        if (finite) {
            quantize_row_q8_K(x, q8buf.data(), d);
            const certhead_q8_K * q8b = (const certhead_q8_K *) q8buf.data();
            for (int64_t b = 0; b < nb && finite; b++) {
                const float db = q8b[b].d;
                if (!std::isfinite(db)) finite = false;
                for (int j = 0; j < QK_K && finite; j++) {
                    const float xv = db * (float) q8b[b].qs[j];
                    if (!std::isfinite(xv)) finite = false;
                    xhat[(size_t) (b * QK_K + j)] = xv;
                }
            }
        }
        int64_t seed = 0;
        float seed_score = 0.0f;
        std::vector<int32_t> keep;
        if (finite) {
            // 2. INT16 quantization of xhat with its norms (contract v2, limit 16383)
            float peak = 0.0f;
            for (int64_t j = 0; j < d; j++) {
                const float ax = std::fabs(xhat[(size_t) j]);
                if (ax > peak) peak = ax;
            }
            const float sx = peak > 0.0f ? peak / (float) X_LIMIT : 1.0f;
            if (!std::isfinite(sx) || sx <= 0.0f) finite = false;
            double ox = 0.0, ax = 0.0, ex = 0.0;
            for (int64_t j = 0; j < d && finite; j++) {
                const double xv = (double) xhat[(size_t) j];
                const double rq = std::nearbyint(xv / (double) sx);
                if (!std::isfinite(rq)) {
                    finite = false;
                    break;
                }
                double q = rq;
                if (q > (double) X_LIMIT) q = (double) X_LIMIT;
                if (q < -(double) X_LIMIT) q = -(double) X_LIMIT;
                qx[(size_t) j] = (int16_t) q;
                const double xh = (double) sx * q;
                const double df = xv - xh;
                ox += xv * xv;
                ax += xh * xh;
                ex += df * df;
            }
            if (finite && (!std::isfinite(ox) || !std::isfinite(ax) || !std::isfinite(ex))) finite = false;
            if (finite) {
                ox = std::sqrt(ox) * SLACK;
                ax = std::sqrt(ax) * SLACK;
                ex = std::sqrt(ex) * SLACK;
                // 3. proxy centre + certified radius for every row; seed = argmax centre (lowest ID)
                double hi = -std::numeric_limits<double>::infinity();
                for (int64_t i = 0; i < v; i++) {
                    const int8_t * qrow = st.qw.data() + (size_t) i * d;
                    int64_t D = 0;
                    for (int64_t j = 0; j < d; j++) D += (int64_t) qrow[j] * (int64_t) qx[(size_t) j];
                    const double c = (double) D * ((double) sx * (double) st.sw[i]);
                    const double r = ((st.gamma * st.ow[i] + st.ew[i]) * ox + st.aw[i] * ex + std::fabs(c) * 1e-12) * SLACK + TINY;
                    center[(size_t) i] = c;
                    radius[(size_t) i] = r;
                    upper[(size_t) i] = c + r;
                    if (c > hi) {
                        hi = c;
                        seed = i;
                    }
                }
                // 4. rescore the seed with llama.cpp's own Q6_K x Q8_K kernel
                seed_score = dot(seed);
                if (!std::isfinite(seed_score)) {
                    finite = false;
                } else {
                    // 5. survivors: seed plus every i != seed with upper_i >= seed_score, ascending ID
                    keep.reserve(64);
                    for (int64_t i = 0; i < v; i++) {
                        if (i == seed || upper[(size_t) i] >= (double) seed_score) keep.push_back((int32_t) i);
                    }
                }
            }
        }
        int32_t pick = 0;
        float pick_score = 0.0f;
        if (!finite) {
            // unsupported numerics: dense scan with the kernel (same as stock llama.cpp)
            float bs = dot(0);
            for (int64_t i = 1; i < v; i++) {
                const float s = dot(i);
                if (s > bs) {
                    bs = s;
                    pick = (int32_t) i;
                }
            }
            pick_score = bs;
        } else if ((int64_t) keep.size() > v / 8) {
            // dense fallback: llama.cpp's full scan over the Q6_K head
            float bs = seed_score;
            for (int64_t i = 0; i < v; i++) {
                if (i == seed) continue;
                const float s = dot(i);
                if (s > bs) {
                    bs = s;
                    pick = (int32_t) i;
                }
            }
            pick_score = bs;
        } else {
            int32_t best = keep[0];
            float bs = best == seed ? seed_score : dot(best);
            for (size_t k = 1; k < keep.size(); k++) {
                const float s = keep[k] == seed ? seed_score : dot(keep[k]);
                if (s > bs) {
                    bs = s;
                    best = keep[k];
                }
            }
            pick = best;
            pick_score = bs;
        }
        if (audit && finite) {
            int64_t violations = 0;
            double max_ratio = 0.0;
            for (int64_t i = 0; i < v; i++) {
                const double zd = (double) dot(i);
                if (!(center[(size_t) i] - radius[(size_t) i] <= zd && zd <= center[(size_t) i] + radius[(size_t) i])) violations++;
                const double ratio = std::fabs(zd - center[(size_t) i]) / radius[(size_t) i];
                if (ratio > max_ratio) max_ratio = ratio;
            }
            fprintf(stderr, "certhead: seed=%lld pick=%lld survivors=%lld fallback=%d violations=%lld maxratio=%.6f\n",
                    (long long) seed, (long long) pick, (long long) keep.size(),
                    (int) ((int64_t) keep.size() > v / 8), (long long) violations, max_ratio);
        }
        // 6. logits row: the chosen token keeps its kernel score, every other entry is -inf
        for (int64_t i = 0; i < v; i++) out[i] = -INFINITY;
        out[pick] = pick_score;
    }
}

}  // namespace

bool certhead_screen_enabled() {
    static const bool enabled = [] {
        const char * e = std::getenv("CERTHEAD_SCREEN");
        return e != nullptr && std::strcmp(e, "1") == 0;
    }();
    return enabled;
}

bool certhead_screen_supported(const ggml_tensor * head, const ggml_tensor * hidden) {
    const char * why = nullptr;
    if (head == nullptr || hidden == nullptr) why = "null tensor";
    else if (head->type != GGML_TYPE_Q6_K) why = "head is not Q6_K";
    else if (hidden->type != GGML_TYPE_F32) why = "hidden is not F32";
    else if (head->ne[0] <= 0 || head->ne[0] % QK_K != 0 || head->ne[1] <= 0) why = "head shape";
    else if (head->ne[0] != hidden->ne[0] || hidden->ne[1] <= 0) why = "hidden shape";
    else if (!ggml_is_contiguous(head) || !ggml_is_contiguous(hidden)) why = "not contiguous";
    else if (head->data == nullptr) why = "head has no data";
    else if (head->buffer == nullptr || !ggml_backend_buffer_is_host(head->buffer)) why = "head is not host memory";
    if (why != nullptr) {
        static const bool debug = std::getenv("CERTHEAD_DEBUG") != nullptr;
        if (debug) {
            fprintf(stderr, "certhead: unsupported (%s) - falling back to the dense head\n", why);
        }
        return false;
    }
    return true;
}

struct ggml_tensor * certhead_screen_build(struct ggml_context * ctx0,
                                           struct ggml_tensor * hidden,
                                           struct ggml_tensor * head) {
    if (!certhead_screen_supported(head, hidden)) {
        return nullptr;
    }
    const certhead_state * st = state_for(head);
    if (st == nullptr) {
        return nullptr;
    }
    ggml_tensor * args[1] = { hidden };
    return ggml_custom_4d(ctx0, GGML_TYPE_F32, head->ne[1], hidden->ne[1], 1, 1, args, 1,
                          certhead_screen_op, GGML_N_TASKS_MAX, const_cast<certhead_state *>(st));
}
