"""Screen the Q6_K tied head of the official LFM3-1.7B Q4_K_M GGUF (roadmap step 6).

For each saved hidden vector (tools/lfm3_extract.py):

  1. reference: a NumPy emulation of the pinned llama.cpp CPU kernel's Q6_K x Q8_K
     dot over the tied head (quantize_row_q8_K_ref + ggml_vec_dot_q6_K_q8_K_generic
     from the pinned checkout); argmax = the kernel's greedy token for that vector.
     A native cross-check (--native N) calls the libggml-cpu functions directly and
     reports the agreement with the emulation.
  2. certificate: the contract v2 INT6 proxy and certified radius on the Q6_K
     dequantized head, computed on the **Q8_K-reconstructed input** xhat = d*[b]*qs
     (the vector the kernel actually multiplies by the dequantized weights). The
     kernel score is a dot over xhat, so the contract certificate must be about
     xhat, not about x: a radius built from x's norms does not cover the kernel
     score (see tools/gguf_red_test.py for a crafted counterexample).
  3. audit: is the kernel score inside [center - radius, upper] for every row, and
     does the screened decision equal the kernel argmax?

This is a measurement over the pinned kernel's numerics; the row bound proved in
proof/math is for the contract's FP32 reference scorer, not for Q8_K/Q6_K yet.

Usage: python tools/gguf_screen.py --gguf PATH [--vectors cache/lfm3] [--limit N]
"""
import argparse
import ctypes as ct
import json
from pathlib import Path

import numpy as np

QK_K = 256
BLOCK_Q6_K = 210
BLOCK_Q8_K = 292  # float d; int8 qs[256]; int16 bsums[16]
SLACK = 1.0000000001
TINY = 1e-19
X_LIMIT = 16383
W_LIMIT = 31


def gamma_for(d):
    g = (d // 32 + 5) * 2.0 ** -24
    return g / (1.0 - g)


def parse_gguf(path):
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from gguf_q6k import parse, Q6_K, BLOCK_Q6_K as B
    version, meta, tensors, data_off, buf = parse(path)
    head = next(t for t in tensors if t['name'] == 'token_embd.weight')
    assert head['type'] == Q6_K and head['dims'] == [2048, 128000]
    start = data_off + head['offset']
    raw = buf[start:start + 128000 * (2048 // QK_K) * B]
    return raw


def unpack_q6(raw, n_rows, d):
    """Q6_K blocks -> (q6 int8 values -32..31, scales int8, d fp32) in ggml order."""
    nb = d // QK_K
    blocks = np.frombuffer(raw, dtype=np.uint8).reshape(n_rows * nb, BLOCK_Q6_K)
    ql = blocks[:, 0:128]
    qh = blocks[:, 128:192]
    sc = blocks[:, 192:208].view(np.int8).reshape(n_rows * nb, 16)
    dw = blocks[:, 208:210].copy().view(np.float16).astype(np.float32).reshape(n_rows, nb)
    q6 = np.empty((n_rows * nb, QK_K), dtype=np.int8)
    for n in (0, 1):
        ql_h = ql[:, n * 64:(n + 1) * 64]
        qh_h = qh[:, n * 32:(n + 1) * 32]
        base = n * 128
        for l in range(32):
            q6[:, base + l] = ((ql_h[:, l] & 0xF) | ((qh_h[:, l] >> 0 & 3) << 4)).astype(np.int16) - 32
            q6[:, base + l + 32] = ((ql_h[:, l + 32] & 0xF) | ((qh_h[:, l] >> 2 & 3) << 4)).astype(np.int16) - 32
            q6[:, base + l + 64] = ((ql_h[:, l] >> 4) | ((qh_h[:, l] >> 4 & 3) << 4)).astype(np.int16) - 32
            q6[:, base + l + 96] = ((ql_h[:, l + 32] >> 4) | ((qh_h[:, l] >> 6 & 3) << 4)).astype(np.int16) - 32
    return q6.reshape(n_rows, d), sc.reshape(n_rows, nb, 16), dw


def quantize_q8_k(x):
    """quantize_row_q8_K_ref: per 256 block, iscale = -127/max (signed max), round."""
    d = len(x)
    nb = d // QK_K
    q8 = np.empty(d, dtype=np.int8)
    da = np.empty(nb, dtype=np.float32)
    for b in range(nb):
        xb = x[b * QK_K:(b + 1) * QK_K]
        i = int(np.argmax(np.abs(xb)))
        mx = np.float32(xb[i])
        if mx == 0:
            q8[b * QK_K:(b + 1) * QK_K] = 0
            da[b] = 0.0
            continue
        iscale = np.float32(-127.0) / mx
        v = np.rint(iscale * xb).astype(np.int32)
        q8[b * QK_K:(b + 1) * QK_K] = np.minimum(127, v).astype(np.int8)
        da[b] = np.float32(1.0) / iscale
    return q8, da


def ggml_q6k_q8k_scores(q6, sc, dw, q8, da, n_rows, d):
    """ggml_vec_dot_q6_K_q8_K_generic for every row, fp32 accumulation."""
    nb = d // QK_K
    q6r = q6.reshape(n_rows, nb, QK_K)
    sums = np.zeros((n_rows, 8), dtype=np.float32)
    for b in range(nb):
        qb = q6r[:, b, :].astype(np.int32)
        q8b = q8[b * QK_K:(b + 1) * QK_K].astype(np.int32)
        prod = (qb * q8b).reshape(n_rows, 16, 2, 8).sum(axis=2)  # (n, 16 groups, 8 lanes)
        aux = (prod * sc[:, b, :, None].astype(np.int32)).sum(axis=1)  # (n, 8) int32
        db = np.float32(dw[:, b] * da[b])
        sums = (sums + db[:, None] * aux.astype(np.float32)).astype(np.float32)
    return sums.sum(axis=1, dtype=np.float32)


def f32(x):
    return np.float32(x)


def contract_screen_setup(head_f32, v, d):
    """INT6 proxy codes and norms (float64, SLACK-inflated) for the dequantized head."""
    w64 = head_f32.astype(np.float64)
    peak = np.abs(w64).max(axis=1)
    scale = np.where(peak > 0, (peak / W_LIMIT).astype(np.float32), np.float32(1.0)).astype(np.float32)
    q = np.clip(np.rint(w64 / scale[:, None].astype(np.float64)), -W_LIMIT, W_LIMIT).astype(np.int8)
    what = scale[:, None].astype(np.float64) * q.astype(np.float64)
    ow = np.sqrt((w64 * w64).sum(axis=1)) * SLACK
    aw = np.sqrt((what * what).sum(axis=1)) * SLACK
    ew = np.sqrt(((w64 - what) ** 2).sum(axis=1)) * SLACK
    return q, scale.astype(np.float64), ow, aw, ew


def contract_quant_x(x):
    x64 = x.astype(np.float64)
    peak = np.abs(x64).max()
    scale = np.float32(peak / X_LIMIT) if peak > 0 else np.float32(1.0)
    qx = np.clip(np.rint(x64 / np.float64(scale)), -X_LIMIT, X_LIMIT).astype(np.int16)
    xhat = np.float64(scale) * qx.astype(np.float64)
    ox = np.sqrt((x64 * x64).sum()) * SLACK
    ax = np.sqrt((xhat * xhat).sum()) * SLACK
    ex = np.sqrt(((x64 - xhat) ** 2).sum()) * SLACK
    return scale, qx, ox, ax, ex


def q8k_reconstruct(q8, da, d):
    """The vector the Q6_K x Q8_K kernel multiplies by the dequantized weights."""
    nb = d // QK_K
    return (da[:, None].astype(np.float32) * q8.reshape(nb, QK_K).astype(np.float32)).reshape(d)


def survivors(upper, seed, seed_score):
    """Survivor set of the certified rule in ascending ID order, seed included.

    The contract rescored rows are: the seed plus every i != seed with
    upper_i >= seed_score (ties kept); the winner is the lowest ID among equal
    scores. Ascending order is what makes np.argmax apply that tie rule.
    """
    mask = upper >= seed_score
    mask[seed] = True
    return np.flatnonzero(mask)


def native_scores(lib, raw_blocks, x, v, d):
    """Call the pinned libggml-cpu Q6_K x Q8_K functions for every row (native check)."""
    fn_q = lib.quantize_row_q8_K_ref
    fn_d = lib.ggml_vec_dot_q6_K_q8_K_generic
    fn_q.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int64]
    fn_q.restype = None
    fn_d.argtypes = [ct.c_int, ct.c_void_p, ct.c_size_t, ct.c_void_p, ct.c_size_t,
                     ct.c_void_p, ct.c_size_t, ct.c_int]
    fn_d.restype = None
    nb = d // QK_K
    yy = np.zeros(nb * BLOCK_Q8_K, dtype=np.uint8)
    xc = np.ascontiguousarray(x, dtype=np.float32)
    fn_q(xc.ctypes.data, yy.ctypes.data, d)
    row_bytes = nb * BLOCK_Q6_K
    z = np.empty(v, dtype=np.float32)
    for k in range(v):
        fn_d(d, z.ctypes.data + 4 * k, 0, raw_blocks.ctypes.data + k * row_bytes, 0, yy.ctypes.data, 0, 1)
    return z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gguf', default='cache/gguf/LFM3-1.7B-Q4_K_M.gguf')
    ap.add_argument('--vectors', default='cache/lfm3')
    ap.add_argument('--head', default='cache/gguf/head.f32')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--native', type=int, default=8, help='vectors to cross-check against libggml-cpu')
    ap.add_argument('--native-lib', default='~/llama.cpp/build/bin/libggml-cpu.so')
    ap.add_argument('--out', default='cache/gguf/screen.json')
    args = ap.parse_args()
    d = Path(args.vectors)
    meta = json.loads((d / 'meta.json').read_text(encoding='utf-8'))
    v, width, positions = meta['v'], meta['d'], meta['positions']
    vectors = np.fromfile(d / 'vectors.f32', dtype=np.float32).reshape(positions, width)
    n = positions if args.limit <= 0 else min(args.limit, positions)
    raw = parse_gguf(args.gguf)
    q6, sc, dw = unpack_q6(raw, v, width)
    head = np.fromfile(args.head, dtype=np.float32).reshape(v, width)
    q, scale_w, ow, aw, ew = contract_screen_setup(head, v, width)
    gamma = gamma_for(width)
    q64 = q.astype(np.float64)
    violations = 0
    mismatches = 0
    rescued = 0
    rescored = 0
    fallbacks = 0
    worst = 0.0
    xhat_gap = 0.0
    for i in range(n):
        x = np.ascontiguousarray(vectors[i])
        q8, da = quantize_q8_k(x)
        xhat = q8k_reconstruct(q8, da, width)
        xhat_gap = max(xhat_gap, float(np.sqrt(((x.astype(np.float64) - xhat.astype(np.float64)) ** 2).sum())))
        zref = ggml_q6k_q8k_scores(q6, sc, dw, q8, da, v, width)
        ref_token = int(np.argmax(zref))
        # the certificate is about xhat — the vector the kernel actually scores
        sx, qx, ox, ax, ex = contract_quant_x(xhat)
        D = q64 @ qx.astype(np.float64)
        center = D * (np.float64(sx) * scale_w)
        radius = ((gamma * ow + ew) * ox + aw * ex + np.abs(center) * 1e-12) * SLACK + TINY
        upper = center + radius
        inside = (center - radius <= zref) & (zref <= upper)
        violations += int((~inside).sum())
        ratio = np.abs(zref - center) / radius
        worst = max(worst, float(ratio.max()))
        seed = int(np.argmax(center))
        seed_score = float(zref[seed])
        keep = survivors(upper, seed, seed_score)
        if len(keep) > v // 8:
            fallbacks += 1
            rescored += v
            pick = ref_token
        else:
            rescored += len(keep)
            pick = int(keep[np.argmax(zref[keep])])
        if seed != ref_token and pick == ref_token:
            rescued += 1
        if pick != ref_token:
            mismatches += 1
    native = {'checked': 0, 'argmaxAgree': 0, 'maxAbsDiff': None}
    if args.native > 0:
        libpath = Path(args.native_lib).expanduser()
        if libpath.exists():
            lib = ct.CDLL(str(libpath))
            lib.ggml_cpu_init()
            blocks = np.frombuffer(raw, dtype=np.uint8)
            m = min(args.native, n)
            diffs = []
            for i in range(m):
                x = np.ascontiguousarray(vectors[i])
                q8, da = quantize_q8_k(x)
                zn = native_scores(lib, blocks, x, v, width)
                ze = ggml_q6k_q8k_scores(q6, sc, dw, q8, da, v, width)
                native['checked'] += 1
                if int(np.argmax(zn)) == int(np.argmax(ze)):
                    native['argmaxAgree'] += 1
                diffs.append(float(np.max(np.abs(zn.astype(np.float64) - ze.astype(np.float64)))))
            native['maxAbsDiff'] = max(diffs)
    out = {
        'positions': n, 'v': v, 'd': width, 'bits': 6,
        'reference': 'NumPy emulation of llama.cpp e922afc quantize_row_q8_K_ref + ggml_vec_dot_q6_K_q8_K_generic',
        'certificateInput': 'Q8_K-reconstructed xhat = d*[b]*qs (the vector the kernel scores)',
        'violations': violations, 'mismatches': mismatches,
        'seedErrorsRescued': rescued, 'meanRowsRescored': rescored / n,
        'fallbacks': fallbacks, 'worstBoundUse': worst,
        'maxXhatNormGap': xhat_gap, 'nativeCrossCheck': native,
    }
    print(json.dumps(out, indent=1))
    Path(args.out).write_text(json.dumps(out, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
