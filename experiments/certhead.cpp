// Research harness for certhead.py. AVX2/FMA/F16C, round-to-nearest, no fast math.
// The reference is this specific packed-weight FP32 reduction, not torch.matmul.
#include <immintrin.h>
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {
using std::vector;
constexpr double slack = 1.0000000001;
constexpr double tiny = 1e-19;
// Contract v2: width up to 2048 (LFM3-1.7B) with an INT6 proxy (limit 31):
// 2048 * 31 * 16383 = 1,040,123,904 < INT32_MAX. INT8 (limit 127) is only
// supported up to width 1024 (2048 * 127 * 16383 overflows INT32).
constexpr int max_width = 2048;
constexpr int x_limit = 16383;
constexpr int w_limit(int bits) { return (1 << (bits - 1)) - 1; }
static_assert(max_width * w_limit(6) * x_limit < INT32_MAX);

struct Norms { double scale, original, approx, error; };

template<class T>
Norms quantize(const float *x, int d, int limit, T *q) {
    double peak = 0;
    for (int i = 0; i < d; ++i) {
        double a = std::abs(double(x[i]));
        if (!(a <= 0x1p20) || (a != 0 && a < 0x1p-40))
            throw std::domain_error("outside experiment range");
        peak = std::max(peak, a);
    }
    // A binary32 scale times any supported integer code fits exactly in binary64.
    double scale = peak ? float(peak / limit) : 1.0;
    double orig = 0, approx = 0, err = 0;
    for (int i = 0; i < d; ++i) {
        int code = std::clamp(int(std::nearbyint(x[i] / scale)), -limit, limit);
        q[i] = T(code);
        double a = scale * code, r = double(x[i]) - a;
        orig += double(x[i]) * x[i];
        approx += a * a;
        err += r * r;
    }
    return {scale, std::sqrt(orig)*slack, std::sqrt(approx)*slack, std::sqrt(err)*slack};
}

inline __m256 load8(const uint16_t *w, bool bf16) {
    auto bits = _mm_loadu_si128(reinterpret_cast<const __m128i *>(w));
    return bf16 ? _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(bits), 16))
                : _mm256_cvtph_ps(bits);
}

// Four independent FMA streams, then five levels of pairwise additions.
inline float dense_dot(const uint16_t *w, const float *x, int d, bool bf16) {
    __m256 a = _mm256_setzero_ps(), b = a, c = a, e = a;
    for (int j = 0; j < d; j += 32) {
        a = _mm256_fmadd_ps(load8(w+j, bf16), _mm256_loadu_ps(x+j), a);
        b = _mm256_fmadd_ps(load8(w+j+8, bf16), _mm256_loadu_ps(x+j+8), b);
        c = _mm256_fmadd_ps(load8(w+j+16, bf16), _mm256_loadu_ps(x+j+16), c);
        e = _mm256_fmadd_ps(load8(w+j+24, bf16), _mm256_loadu_ps(x+j+24), e);
    }
    __m256 s = _mm256_add_ps(_mm256_add_ps(a, b), _mm256_add_ps(c, e));
    __m128 y = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
    y = _mm_add_ps(y, _mm_movehl_ps(y, y));
    return _mm_cvtss_f32(_mm_add_ss(y, _mm_shuffle_ps(y, y, 0x55)));
}

inline int proxy_dot(const int8_t *w, const int16_t *x, int d) {
    __m256i s = _mm256_setzero_si256();
    for (int j = 0; j < d; j += 16) {
        auto q = _mm_loadu_si128(reinterpret_cast<const __m128i *>(w+j));
        auto h = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x+j));
        s = _mm256_add_epi32(s, _mm256_madd_epi16(_mm256_cvtepi8_epi16(q), h));
    }
    auto a = _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
    a = _mm_add_epi32(a, _mm_srli_si128(a, 8));
    return _mm_cvtsi128_si32(_mm_add_epi32(a, _mm_srli_si128(a, 4)));
}

struct Head {
    int v, d;
    bool bf16;
    double gamma;
    vector<uint16_t> w;
    vector<int8_t> q;
    vector<Norms> norms;
    vector<double> upper;
    vector<int> candidates;

    Head(const float *src, int rows, int width, bool bf, int bits)
        : v(rows), d(width), bf16(bf), w(size_t(v)*d), q(w.size()), norms(v), upper(v) {
        double gu = (d/32 + 5) * 0x1p-24;
        gamma = gu / (1.0 - gu);
        candidates.reserve(v);
        for (int i = 0; i < v; ++i) {
            norms[i] = quantize(src+i*d, d, (1 << (bits-1))-1, q.data()+i*d);
            for (int j = i*d; j < (i+1)*d; ++j) {
                if (bf16) {
                    uint32_t u = std::bit_cast<uint32_t>(src[j]);
                    if (u & 65535) throw std::domain_error("not BF16");
                    w[j] = u >> 16;
                } else {
                    w[j] = _cvtss_sh(src[j], 0);
                    if (_cvtsh_ss(w[j]) != src[j]) throw std::domain_error("not FP16");
                }
            }
        }
    }

    float dot(int i, const float *x) const { return dense_dot(w.data()+i*d, x, d, bf16); }

    int dense(const float *x) const {
        int best = 0;
        float score = dot(0, x);
        for (int i = 1; i < v; ++i) {
            float z = dot(i, x);
            if (z > score) { best = i; score = z; }
        }
        return best;
    }

    int screen(const float *x, double *audit) {
        int16_t h[max_width];
        Norms a = quantize(x, d, x_limit, h);
        double high = -std::numeric_limits<double>::infinity(), max_ratio = 0;
        int seed = 0;
        for (int i = 0; i < v; ++i) {
            const Norms &b = norms[i];
            double center = proxy_dot(q.data()+i*d, h, d) * (a.scale*b.scale);
            // Reference FMA error + W residual + activation residual + FP64 guard.
            double radius = ((gamma*b.original + b.error)*a.original + b.approx*a.error
                             + std::abs(center)*1e-12)*slack + tiny;
            // round the upper up (see upper_ge in proof/math/src/Upp.antt)
            upper[i] = (center + radius) + (std::fabs(center) + std::fabs(radius)) * 0x1p-49 + 0x1p-1070;
            if (center > high) { seed = i; high = center; }
            if (audit) {
                double z = dot(i, x);
                if (!(center-radius <= z && z <= upper[i])) throw std::logic_error("bound violation");
                max_ratio = std::max(max_ratio, std::abs(z-center) / radius);
            }
        }
        int best = seed;
        float score = dot(seed, x);
        candidates.clear();
        for (int i = 0; i < v; ++i)
            if (upper[i] >= score && i != seed) candidates.push_back(i);
        bool fallback = candidates.size()+1 > size_t(v)/8;
        if (audit) {
            audit[0] = seed;
            audit[1] = double(candidates.size()+1);
            audit[2] = fallback;
            audit[3] = max_ratio;
        }
        if (fallback) return dense(x);
        for (int i : candidates) {
            float z = dot(i, x);
            if (z > score || (z == score && i < best)) { best = i; score = z; }
        }
        return best;
    }
};
} // namespace

// Local trusted fixtures only. One head per thread. No pointer is retained from Python.
extern "C" void *create_head(const float *w, int v, int d, int bf16, int bits) {
    if (!w || v <= 0 || d <= 0 || d > max_width || d%32 || v > INT32_MAX/d ||
        (bits != 8 && bits != 6 && bits != 4) || (_mm_getcsr() & 0xe040)) return nullptr;
    // the proxy integer dot must fit signed INT32: d * limit * x_limit < 2^31
    if (int64_t(d) * w_limit(bits) * x_limit >= INT32_MAX) return nullptr;
    try { return new Head(w, v, d, bf16, bits); } catch (...) { return nullptr; }
}
extern "C" void destroy_head(void *p) { delete static_cast<Head *>(p); }
extern "C" int choose(void *p, const float *x, int screen, double *audit) {
    if (!p || !x || (_mm_getcsr() & 0xe040)) return -1;
    auto &head = *static_cast<Head *>(p);
    try { return screen ? head.screen(x, audit) : head.dense(x); } catch (...) { return -1; }
}
