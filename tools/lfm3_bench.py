"""Paired timing of dense vs certified screening on the LFM3-1.7B head (roadmap step 7).

Times the C++ oracle's choose(screen=0) (dense BF16 head) and choose(screen=1)
(INT6 proxy screen) over the saved hidden vectors on the same process, after a
warmup, alternating the order to cancel drift.

Scope: head step only, single-threaded (the 24 threads belong to the extraction
run), head data unpacked (BF16 head 524 MB, INT6 codes as int8 262 MB — not the
packed 196.6 MB INT6 form), no body, no KV cache, no tokenizer.

Usage: python tools/lfm3_bench.py --lib build/certhead.so --dir cache/lfm3
"""
import argparse
import ctypes as ct
import json
import time
from pathlib import Path

import numpy as np


def library(path):
    lib = ct.CDLL(str(Path(path).resolve()))
    lib.create_head.argtypes = [ct.c_void_p] + [ct.c_int] * 4
    lib.create_head.restype = ct.c_void_p
    lib.destroy_head.argtypes = [ct.c_void_p]
    lib.destroy_head.restype = None
    lib.choose.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int, ct.POINTER(ct.c_double)]
    lib.choose.restype = ct.c_int
    return lib


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lib', default='build/certhead.so')
    ap.add_argument('--dir', default='cache/lfm3')
    ap.add_argument('--rounds', type=int, default=3)
    args = ap.parse_args()
    d = Path(args.dir)
    meta = json.loads((d / 'meta.json').read_text(encoding='utf-8'))
    v, width, positions = meta['v'], meta['d'], meta['positions']
    packed = np.fromfile(d / 'head.bf16.bin', dtype=np.uint16).reshape(v, width)
    head = np.ascontiguousarray((packed.astype(np.uint32) << 16).view(np.float32))
    vectors = np.fromfile(d / 'vectors.f32', dtype=np.float32).reshape(positions, width)
    lib = library(args.lib)
    ptr = lib.create_head(head.ctypes.data, v, width, 1, 6)
    if not ptr:
        raise SystemExit('create_head failed')
    audit = (ct.c_double * 4)()
    n = min(positions, 96)
    xs = [np.ascontiguousarray(vectors[i]) for i in range(n)]
    for x in xs[:2]:
        lib.choose(ptr, x.ctypes.data, 0, None)
        lib.choose(ptr, x.ctypes.data, 1, None)
    # rows rescored per position (audited pass, not timed); audit returns -1 on violation
    rows = 0
    for x in xs:
        z = lib.choose(ptr, x.ctypes.data, 1, audit)
        if z < 0:
            raise SystemExit('audited choose failed (bound violation or invalid input)')
        rows += int(audit[1])
    dense_ms, screen_ms = [], []
    for r in range(args.rounds):
        order = [(0, dense_ms), (1, screen_ms)] if r % 2 == 0 else [(1, screen_ms), (0, dense_ms)]
        for mode, bucket in order:
            t0 = time.perf_counter()
            for x in xs:
                z = lib.choose(ptr, x.ctypes.data, mode, None)
                if z < 0:
                    raise SystemExit('choose failed')
            bucket.append((time.perf_counter() - t0) * 1000 / n)
    lib.destroy_head(ptr)
    dm = float(np.median(dense_ms))
    sm = float(np.median(screen_ms))
    out = {
        'positions': n, 'v': v, 'd': width, 'bits': 6, 'rounds': args.rounds,
        'denseMsPerPosition': dm, 'screenMsPerPosition': sm,
        'speedup': dm / sm, 'meanRowsRescored': rows / n,
    }
    print(json.dumps(out, indent=1))
    (d / 'bench.json').write_text(json.dumps(out, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
