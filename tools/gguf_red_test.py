"""Red test: the GGUF certificate must be computed on the Q8_K-reconstructed input.

Preserved from the review at b8cf042. For a crafted valid input x (|x_i| <= 2^20,
nonzero |x_i| >= 2^-40) built from the actual dequantized Q6_K head
(cache/gguf/head.f32, 128000 x 2048 from the official Q4_K_M GGUF):

  * a certificate whose radius is built from x's norms does NOT cover the kernel
    score: the dense ID is outside its own certified interval, is dropped from the
    survivor set, and the screened pick is wrong (no fallback triggers);
  * the same certificate computed on xhat = dequant(Q8_K(x)) — the vector the
    Q6_K x Q8_K kernel actually multiplies by the dequantized weights — covers the
    native kernel score and returns the dense ID.

Requires cache/gguf/head.f32, the official GGUF and the pinned llama.cpp checkout
(libggml-cpu.so). Usage: python tools/gguf_red_test.py [--gguf PATH]
"""
import argparse
import ctypes as ct
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gguf_screen as g  # noqa: E402


def certificate(q64, sw, ow, aw, ew, gamma, x):
    sx, qx, ox, ax, ex = g.contract_quant_x(x)
    D = q64 @ qx.astype(np.float64)
    center = D * (np.float64(sx) * sw)
    radius = ((gamma * ow + ew) * ox + aw * ex + np.abs(center) * 1e-12) * g.SLACK + g.TINY
    return center, radius


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gguf', default='cache/gguf/LFM3-1.7B-Q4_K_M.gguf')
    ap.add_argument('--head', default='cache/gguf/head.f32')
    ap.add_argument('--native-lib', default='~/llama.cpp/build/bin/libggml-cpu.so')
    args = ap.parse_args()
    v, d = 128000, 2048
    w = np.memmap(args.head, mode='r', dtype=np.float32, shape=(v, d))
    raw = g.parse_gguf(args.gguf)
    blocks = np.frombuffer(raw, dtype=np.uint8)
    lib = ct.CDLL(str(Path(args.native_lib).expanduser()))
    lib.ggml_cpu_init()
    q, sw, ow, aw, ew = g.contract_screen_setup(np.asarray(w), v, d)
    gamma = g.gamma_for(d)
    q64 = q.astype(np.float64)
    # crafted valid x: 8 columns, one 1.0 per 256-block, tiny values elsewhere
    J = 8
    peaks = np.arange(J)[:, None] + np.arange(8)[None, :] * 256
    zs = np.column_stack([w[:, i].sum(axis=1) for i in peaks])
    id0 = np.argmax(zs, axis=0)
    xs = -np.sign(np.asarray(w[id0])) * np.float32(0.499 / 127)
    xs[np.arange(J)[:, None], peaks] = 1
    out = {'crafted': [], 'xCertificateViolations': 0, 'xhatCertificateViolations': 0}
    for j in range(J):
        x = np.ascontiguousarray(xs[j], dtype=np.float32)
        q8, da = g.quantize_q8_k(x)
        xhat = g.q8k_reconstruct(q8, da, d)
        zn = g.native_scores(lib, blocks, x, v, d)
        ref = int(np.argmax(zn))
        c_x, r_x = certificate(q64, sw, ow, aw, ew, gamma, x)
        up_x = c_x + r_x
        seed_x = int(np.argmax(c_x))
        keep_x = np.append(np.nonzero((up_x >= zn[seed_x]) & (np.arange(v) != seed_x))[0], seed_x)
        pick_x = int(keep_x[np.argmax(zn[keep_x])]) if len(keep_x) <= v // 8 else ref
        viol_x = int(np.sum(np.abs(zn.astype(np.float64) - c_x) > r_x))
        out['xCertificateViolations'] += viol_x
        c_h, r_h = certificate(q64, sw, ow, aw, ew, gamma, xhat)
        up_h = c_h + r_h
        seed_h = int(np.argmax(c_h))
        keep_h = np.append(np.nonzero((up_h >= zn[seed_h]) & (np.arange(v) != seed_h))[0], seed_h)
        pick_h = int(keep_h[np.argmax(zn[keep_h])]) if len(keep_h) <= v // 8 else ref
        viol_h = int(np.sum(np.abs(zn.astype(np.float64) - c_h) > r_h))
        out['xhatCertificateViolations'] += viol_h
        out['crafted'].append({
            'dense': ref, 'denseScore': float(zn[ref]),
            'xSeed': seed_x, 'xPick': pick_x, 'xDenseInKeep': bool(ref in keep_x),
            'xUpperAtDense': float(up_x[ref]), 'xViolations': viol_x,
            'xhatSeed': seed_h, 'xhatPick': pick_h, 'xhatDenseInKeep': bool(ref in keep_h),
            'xhatViolations': viol_h,
        })
    print(json.dumps(out, indent=1))
    ok = out['xCertificateViolations'] > 0 and out['xhatCertificateViolations'] == 0 and \
        any(c['xPick'] != c['dense'] for c in out['crafted']) and \
        all(c['xhatPick'] == c['dense'] for c in out['crafted'])
    print('RED TEST ' + ('PASS: x-based certificate fails, xhat-based certificate covers' if ok else 'UNEXPECTED'))
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
