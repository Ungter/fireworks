"""Replay the LFM3-1.7B baseline fixtures through the C++ oracle (roadmap step 1).

Loads <dir>/head.bf16.bin (tied BF16 head), vectors.f32 and tokens.i32 written by
tools/lfm3_extract.py, builds the contract v2 head (BF16, INT6 proxy, width 2048,
v = 128000) in the C++ oracle and checks, for every saved hidden vector:

  * the certified interval covers the reference score of every row (audit)
  * the screened greedy decision equals the dense one
  * statistics: seed errors rescued, rows rescored, fallbacks, bound use

Usage: python tools/lfm3_replay.py --lib build/certhead.so [--dir cache/lfm3]
"""
import argparse
import ctypes as ct
import json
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
    ap.add_argument('--bits', type=int, default=6)
    args = ap.parse_args()
    d = Path(args.dir)
    meta = json.loads((d / 'meta.json').read_text(encoding='utf-8'))
    v, width, positions = meta['v'], meta['d'], meta['positions']
    packed = np.fromfile(d / 'head.bf16.bin', dtype=np.uint16).reshape(v, width)
    head = np.ascontiguousarray((packed.astype(np.uint32) << 16).view(np.float32))
    vectors = np.fromfile(d / 'vectors.f32', dtype=np.float32).reshape(positions, width)
    tokens = np.fromfile(d / 'tokens.i32', dtype=np.int32)
    lib = library(args.lib)
    ptr = lib.create_head(head.ctypes.data, v, width, 1, args.bits)
    if not ptr:
        raise SystemExit('create_head failed')
    audit = (ct.c_double * 4)()
    mismatches = 0
    referenceMismatches = 0
    rescued = 0
    rescored = 0
    fallbacks = 0
    worst = 0.0
    try:
        for i in range(positions):
            x = np.ascontiguousarray(vectors[i])
            z_dense = lib.choose(ptr, x.ctypes.data, 0, audit)
            if z_dense < 0:
                raise SystemExit(f'position {i}: dense failed')
            z_screen = lib.choose(ptr, x.ctypes.data, 1, audit)
            if z_screen < 0:
                raise SystemExit(f'position {i}: bound violation or invalid')
            if z_screen != z_dense:
                mismatches += 1
            if z_dense != int(tokens[i]):
                referenceMismatches += 1
            if audit[0] != z_dense and z_screen == z_dense:
                rescued += 1
            rescored += int(audit[1])
            fallbacks += int(audit[2])
            worst = max(worst, float(audit[3]))
    finally:
        lib.destroy_head(ptr)
    out = {
        'model': meta['model'], 'revision': meta['revision'], 'v': v, 'd': width,
        'bits': args.bits, 'positions': positions, 'mismatches': mismatches,
        'referenceMismatches': referenceMismatches,
        'seedErrorsRescued': rescued, 'meanRowsRescored': rescored / positions,
        'fallbacks': fallbacks, 'worstBoundUse': worst, 'violations': 0,
    }
    print(json.dumps(out, indent=1))
    (d / f'replay.bits{args.bits}.json').write_text(json.dumps(out, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
