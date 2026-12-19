"""Tie regression: the certified screen must return the lowest ID among equal scores.

Valid Q6_K fixture (review at 61e41b9): v = 16, d = 2048, unit block scales,
w[0,0] = w[1,0] = 31, w[1,16] = 60 (code 30 x subscale 2), all else zero.
With x = e0 the reference scores are [31, 31, 0, ...]; the seed is row 0 and the
survivor set must be scanned in ascending ID order so that the lowest tied ID wins.
An earlier version appended the seed last and returned row 1.

Usage: python tools/gguf_tie_test.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gguf_screen as g  # noqa: E402
from gguf_q6k import dequant_q6k  # noqa: E402


def pack_q6k(q6, sc, dw):
    """Pack q6 codes (-32..31), int8 sub-scales and fp16 block scales into Q6_K blocks."""
    v, d = q6.shape
    nb = d // 256
    out = np.zeros((v, nb, g.BLOCK_Q6_K), dtype=np.uint8)
    for r in range(v):
        for b in range(nb):
            blk = out[r, b]
            q = q6[r, b * 256:(b + 1) * 256].astype(np.int32) + 32
            ql = blk[0:128]
            qh = blk[128:192]
            for n in (0, 1):
                base = n * 128
                for l in range(32):
                    q1, q2 = q[base + l], q[base + l + 32]
                    q3, q4 = q[base + l + 64], q[base + l + 96]
                    ql[n * 64 + l] = (q1 & 0xF) | ((q3 & 0xF) << 4)
                    ql[n * 64 + l + 32] = (q2 & 0xF) | ((q4 & 0xF) << 4)
                    qh[n * 32 + l] = ((q1 >> 4) & 3) | (((q2 >> 4) & 3) << 2) | \
                        (((q3 >> 4) & 3) << 4) | (((q4 >> 4) & 3) << 6)
            blk[192:208] = sc[r, b].astype(np.int8).view(np.uint8)
            blk[208:210] = np.array([dw[r, b]], dtype=np.float16).view(np.uint8)
    return out.tobytes()


def main():
    v, d = 16, 2048
    nb = d // 256
    q6 = np.zeros((v, d), dtype=np.int8)
    sc = np.ones((v, nb, 16), dtype=np.int8)
    dw = np.ones((v, nb), dtype=np.float32)
    q6[0, 0] = 31
    q6[1, 0] = 31
    q6[1, 16] = 30
    sc[1, 0, 1] = 2
    raw = pack_q6k(q6, sc, dw)
    w = dequant_q6k(raw, v, d)
    assert w[0, 0] == 31 and w[1, 0] == 31 and w[1, 16] == 60, (w[0, 0], w[1, 0], w[1, 16])
    assert float(np.abs(w).sum()) == 31 + 31 + 60
    q6u, scu, dwu = g.unpack_q6(raw, v, d)
    x = np.zeros(d, dtype=np.float32)
    x[0] = 1
    q8, da = g.quantize_q8_k(x)
    zref = g.ggml_q6k_q8k_scores(q6u, scu, dwu, q8, da, v, d)
    dense = int(np.argmax(zref))
    q, sw, ow, aw, ew = g.contract_screen_setup(w, v, d)
    sx, qx, ox, ax, ex = g.contract_quant_x(x)
    D = q.astype(np.float64) @ qx.astype(np.float64)
    center = D * (np.float64(sx) * sw)
    radius = ((g.gamma_for(d) * ow + ew) * ox + aw * ex + np.abs(center) * 1e-12) * g.SLACK + g.TINY
    upper = center + radius
    seed = int(np.argmax(center))
    keep = g.survivors(upper, seed, float(zref[seed]))
    pick = int(keep[np.argmax(zref[keep])]) if len(keep) <= v // 8 else dense
    # direct tie-rule check: seed 0 tied with row 1 -> ascending keep must pick 0
    keep_direct = g.survivors(np.array([1.0, 1.0, 0.0, 0.0]), 0, 1.0)
    out = {
        'scores': [float(zref[0]), float(zref[1])], 'centers': [float(center[0]), float(center[1])],
        'seed': seed, 'keep': [int(k) for k in keep], 'dense': dense, 'pick': pick,
        'survivorsDirect': [int(k) for k in keep_direct],
    }
    print(out)
    ok = dense == 0 and pick == 0 and seed == 0 and list(keep) == [0, 1] and list(keep_direct) == [0, 1]
    print('TIE TEST ' + ('PASS' if ok else 'FAIL'))
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
