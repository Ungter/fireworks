"""Run stock llama.cpp and the CertHead-screened build on the same GGUF prompts.

Requires the patched llama.cpp checkout (tools/llama_patch/, CERTHEAD_SCREEN=1)
and build/llama_greedy linked against it. Runs the same prompts twice — dense
(screening off) and screened — compares the greedy token IDs, records per-run
wall time, and writes cache/gguf/screen_llama.json.

Usage: python tools/gguf_screen_llama.py [--gguf PATH] [--prompts N] [--steps 24]
"""
import argparse
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np


def parse(text):
    runs, cur = [], None
    for line in text.splitlines():
        if line.startswith('prompt '):
            cur = {'promptIds': [int(x) for x in line.split(':', 1)[1].split()], 'tokens': []}
        elif line.startswith('tokens:'):
            cur['tokens'] = [int(x) for x in line.split(':', 1)[1].split()]
            runs.append(cur)
        elif line.startswith('step0:'):
            parts = dict(kv.split('=') for kv in line.split()[1:])
            cur['step0'] = {'best': int(parts['best']), 'score': float(parts['score']),
                            'finite': int(parts['finite'])}
    return runs


def run(bin_path, gguf, steps, prompts, screen):
    env = dict(os.environ)
    if screen:
        env['CERTHEAD_SCREEN'] = '1'
    else:
        env.pop('CERTHEAD_SCREEN', None)
    t0 = time.perf_counter()
    res = subprocess.run([bin_path, gguf, str(steps)] + prompts, capture_output=True, env=env)
    dt = time.perf_counter() - t0
    runs = parse(res.stdout.decode('utf-8', errors='replace'))
    return runs, dt, res.returncode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gguf', default='cache/gguf/LFM3-1.7B-Q4_K_M.gguf')
    ap.add_argument('--meta', default='cache/lfm3/meta.json')
    ap.add_argument('--bin', default='build/llama_greedy')
    ap.add_argument('--prompts', type=int, default=16)
    ap.add_argument('--steps', type=int, default=24)
    ap.add_argument('--out', default='cache/gguf/screen_llama.json')
    args = ap.parse_args()
    meta = json.loads(Path(args.meta).read_text(encoding='utf-8'))
    prompts = meta['prompts'][:args.prompts]
    dense, dt_dense, rc1 = run(args.bin, args.gguf, args.steps, prompts, screen=False)
    screen, dt_screen, rc2 = run(args.bin, args.gguf, args.steps, prompts, screen=True)
    problems = []
    if rc1 != 0:
        problems.append(f'dense run exit code {rc1}')
    if rc2 != 0:
        problems.append(f'screen run exit code {rc2}')
    for name, runs in (('dense', dense), ('screen', screen)):
        if len(runs) != len(prompts):
            problems.append(f'{name}: {len(runs)} prompt runs, expected {len(prompts)}')
        for i, r in enumerate(runs):
            if len(r['tokens']) != args.steps:
                problems.append(f'{name}: prompt {i} has {len(r["tokens"])} tokens, expected {args.steps}')
            if 'step0' not in r:
                problems.append(f'{name}: prompt {i} has no step0 line')
    if any('step0' in r and r['step0']['finite'] != 1 for r in screen):
        problems.append('screen run has a step0 row without exactly one finite logit')
    if any('step0' in r and r['step0']['finite'] <= 1 for r in dense):
        problems.append('dense run step0 row does not have a full logits vector')
    if problems:
        raise SystemExit('validation failed: ' + '; '.join(problems))
    d_tokens = np.asarray([t for r in dense for t in r['tokens']], dtype=np.int32)
    s_tokens = np.asarray([t for r in screen for t in r['tokens']], dtype=np.int32)
    finite = [r['step0']['finite'] for r in screen]
    same_score = all(
        abs(r['step0']['score'] - d['step0']['score']) < 1e-6
        for r, d in zip(screen, dense)
    )
    if not same_score:
        raise SystemExit('validation failed: step-0 score differs between dense and screen')
    out = {
        'prompts': len(prompts), 'steps': args.steps, 'positions': int(len(d_tokens)),
        'denseSeconds': dt_dense, 'screenSeconds': dt_screen,
        'denseTokensPerSec': float(len(d_tokens) / dt_dense),
        'screenTokensPerSec': float(len(s_tokens) / dt_screen),
        'tokensIdentical': bool(np.array_equal(d_tokens, s_tokens)),
        'differingPositions': int((d_tokens != s_tokens).sum()),
        'screenFiniteLogits': finite, 'step0ScoreMatchesDense': bool(same_score),
        'denseRuns': dense, 'screenRuns': screen,
    }
    print(json.dumps({k: v for k, v in out.items() if k not in ('denseRuns', 'screenRuns')}, indent=1))
    Path(args.out).write_text(json.dumps(out), encoding='utf-8')


if __name__ == '__main__':
    main()
