"""Paired llama.cpp trials: stock (dense) vs CertHead screening on the same GGUF (roadmap step 7).

Runs the same prompts and generation length in both modes, alternating the order
per round to cancel drift. Records wall time, tokens per second, peak RSS
(VmHWM sampled every 0.25 s, KiB) and the token IDs of every run.

Energy is not measured (no RAPL/whole-device meter exposed in WSL).

Usage: python tools/gguf_paired_llama.py [--gguf PATH] [--prompts 4] [--steps 24] [--rounds 3]
"""
import argparse
import json
import os
import subprocess
import threading
import time
from pathlib import Path

import numpy as np


def parse_tokens(text):
    tokens, cur = [], None
    for line in text.splitlines():
        if line.startswith('prompt '):
            cur = []
        elif line.startswith('tokens:') and cur is not None:
            cur = [int(x) for x in line.split(':', 1)[1].split()]
            tokens.extend(cur)
    return tokens


def peak_rss_kb(pid):
    try:
        with open(f'/proc/{pid}/status', 'r', encoding='utf-8') as f:
            for line in f:
                if line.startswith('VmHWM:'):
                    return int(line.split()[1])
    except OSError:
        pass
    return 0


def run(bin_path, gguf, steps, prompts, screen):
    env = dict(os.environ)
    if screen:
        env['CERTHEAD_SCREEN'] = '1'
    else:
        env.pop('CERTHEAD_SCREEN', None)
    env.pop('CERTHEAD_AUDIT', None)
    t0 = time.perf_counter()
    proc = subprocess.Popen([bin_path, gguf, str(steps)] + prompts, stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL, env=env)
    chunks = []

    def reader():
        while True:
            data = proc.stdout.read(65536)
            if not data:
                break
            chunks.append(data)

    th = threading.Thread(target=reader, daemon=True)
    th.start()
    peak = 0
    while proc.poll() is None:
        peak = max(peak, peak_rss_kb(proc.pid))
        time.sleep(0.25)
    th.join(timeout=30)
    dt = time.perf_counter() - t0
    rc = proc.wait()
    out = b''.join(chunks).decode('utf-8', errors='replace')
    toks = parse_tokens(out)
    return {'seconds': dt, 'tokensPerSec': len(toks) / dt if dt > 0 else 0.0,
            'peakRssKb': peak, 'tokens': toks, 'returncode': rc}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gguf', default='cache/gguf/LFM3-1.7B-Q4_K_M.gguf')
    ap.add_argument('--meta', default='cache/lfm3/meta.json')
    ap.add_argument('--bin', default='build/llama_greedy')
    ap.add_argument('--prompts', type=int, default=4)
    ap.add_argument('--steps', type=int, default=24)
    ap.add_argument('--rounds', type=int, default=3)
    ap.add_argument('--out', default='cache/gguf/paired_llama.json')
    args = ap.parse_args()
    meta = json.loads(Path(args.meta).read_text(encoding='utf-8'))
    prompts = meta['prompts'][:args.prompts]
    expected = args.steps * len(prompts)
    runs = {'dense': [], 'screen': []}
    agree = 0
    for r in range(args.rounds):
        order = ['dense', 'screen'] if r % 2 == 0 else ['screen', 'dense']
        for mode in order:
            res = run(args.bin, args.gguf, args.steps, prompts, screen=(mode == 'screen'))
            if res['returncode'] != 0:
                raise SystemExit(f'round {r} {mode}: exit code {res["returncode"]}')
            if len(res['tokens']) != expected:
                raise SystemExit(f'round {r} {mode}: {len(res["tokens"])} tokens, expected {expected}')
            runs[mode].append(res)
            print(f'round {r} {mode}: {res["seconds"]:.1f}s {res["tokensPerSec"]:.3f} tok/s peak {res["peakRssKb"]} kB', flush=True)
        if runs['dense'][-1]['tokens'] == runs['screen'][-1]['tokens']:
            agree += 1
    gains = [(s['tokensPerSec'] / d['tokensPerSec'] - 1.0) * 100.0
             for d, s in zip(runs['dense'], runs['screen'])]
    out = {
        'prompts': len(prompts), 'steps': args.steps, 'rounds': args.rounds,
        'positionsPerRun': expected,
        'roundsWithIdenticalTokens': agree,
        'roundGainPercent': gains,
        'dense': {'seconds': [r['seconds'] for r in runs['dense']],
                  'tokensPerSec': [r['tokensPerSec'] for r in runs['dense']],
                  'peakRssKb': [r['peakRssKb'] for r in runs['dense']],
                  'tokens': [r['tokens'] for r in runs['dense']]},
        'screen': {'seconds': [r['seconds'] for r in runs['screen']],
                   'tokensPerSec': [r['tokensPerSec'] for r in runs['screen']],
                   'peakRssKb': [r['peakRssKb'] for r in runs['screen']],
                   'tokens': [r['tokens'] for r in runs['screen']]},
    }
    dm = float(np.median(out['dense']['tokensPerSec']))
    sm = float(np.median(out['screen']['tokensPerSec']))
    out['medianTokensPerSec'] = {'dense': dm, 'screen': sm, 'ratio': sm / dm}
    out['medianRoundGainPercent'] = float(np.median(gains))
    out['maxPeakRssKb'] = {'dense': max(out['dense']['peakRssKb']),
                           'screen': max(out['screen']['peakRssKb'])}
    print(json.dumps({k: v for k, v in out.items() if k not in ('dense', 'screen')}, indent=1))
    Path(args.out).write_text(json.dumps(out), encoding='utf-8')


if __name__ == '__main__':
    main()
