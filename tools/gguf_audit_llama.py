"""Audit the certified bounds inside the patched llama.cpp run (CERTHEAD_SCREEN=1 CERTHEAD_AUDIT=1).

Runs the patched llama.cpp greedy binary on the prompts and aggregates the
`certhead:` stderr lines emitted per decoded token: interval violations against
llama.cpp's own Q6_K x Q8_K kernel score, worst bound use, survivors, fallbacks.

Usage: python tools/gguf_audit_llama.py [--gguf PATH] [--prompts 16] [--steps 24]
"""
import argparse
import json
import os
import re
import subprocess
from pathlib import Path

LINE = re.compile(
    r'certhead: seed=(\d+) pick=(\d+) dense=(\d+) pickok=(\d+) survivors=(\d+) fallback=(\d+) '
    r'violations=(\d+) maxratio=([0-9.]+)')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gguf', default='cache/gguf/LFM3-1.7B-Q4_K_M.gguf')
    ap.add_argument('--meta', default='cache/lfm3/meta.json')
    ap.add_argument('--bin', default='build/llama_greedy')
    ap.add_argument('--prompts', type=int, default=16)
    ap.add_argument('--steps', type=int, default=24)
    ap.add_argument('--out', default='cache/gguf/audit_llama.json')
    args = ap.parse_args()
    meta = json.loads(Path(args.meta).read_text(encoding='utf-8'))
    prompts = meta['prompts'][:args.prompts]
    env = dict(os.environ)
    env['CERTHEAD_SCREEN'] = '1'
    env['CERTHEAD_AUDIT'] = '1'
    res = subprocess.run([args.bin, args.gguf, str(args.steps)] + prompts, capture_output=True, env=env)
    if res.returncode != 0:
        raise SystemExit(f'llama_greedy exit code {res.returncode}')
    err = res.stderr.decode('utf-8', errors='replace')
    rows = [m.groups() for m in LINE.finditer(err)]
    n = len(rows)
    expected = len(prompts) * args.steps
    if n != expected:
        raise SystemExit(f'validation failed: {n} audit lines, expected {expected} '
                         f'({len(prompts)} prompts x {args.steps} steps)')
    out = {
        'positions': n, 'prompts': len(prompts), 'steps': args.steps,
        'violations': sum(int(r[6]) for r in rows),
        'pickMismatches': sum(1 for r in rows if int(r[3]) == 0 or r[1] != r[2]),
        'maxBoundUse': max((float(r[7]) for r in rows), default=0.0),
        'meanSurvivors': (sum(int(r[4]) for r in rows) / n) if n else None,
        'fallbacks': sum(1 for r in rows if int(r[5])),
        'seedChanged': sum(1 for r in rows if r[0] != r[1]),
    }
    if out['pickMismatches'] != 0:
        raise SystemExit(f"validation failed: {out['pickMismatches']} picks differ from the dense argmax")
    print(json.dumps(out, indent=1))
    Path(args.out).write_text(json.dumps(out, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
