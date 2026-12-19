"""Record the demo: stock and screened llama.cpp generate the same text (roadmap step 8).

Runs the patched llama_greedy twice — dense (screening off) and screened
(CERTHEAD_SCREEN=1) — on the first prompts of the LFM3 fixture set, checks the
greedy token IDs are identical, decodes both to text with the HF tokenizer and
writes docs/results/demo-transcript.md.

Usage: python tools/gguf_demo.py [--gguf PATH] [--prompts 3] [--steps 24]
"""
import argparse
import json
import os
import subprocess
from pathlib import Path


def run(bin_path, gguf, steps, prompts, screen):
    env = dict(os.environ)
    env.pop('CERTHEAD_AUDIT', None)
    if screen:
        env['CERTHEAD_SCREEN'] = '1'
    else:
        env.pop('CERTHEAD_SCREEN', None)
    res = subprocess.run([bin_path, gguf, str(steps)] + prompts, capture_output=True, env=env)
    if res.returncode != 0:
        raise SystemExit(f'llama_greedy exit code {res.returncode} (screen={screen})')
    runs, cur = [], None
    for line in res.stdout.decode('utf-8', errors='replace').splitlines():
        if line.startswith('prompt '):
            cur = {'promptIds': [int(x) for x in line.split(':', 1)[1].split()], 'tokens': []}
        elif line.startswith('tokens:') and cur is not None:
            cur['tokens'] = [int(x) for x in line.split(':', 1)[1].split()]
            runs.append(cur)
    if len(runs) != len(prompts) or any(len(r['tokens']) != steps for r in runs):
        raise SystemExit(f'validation failed (screen={screen}): {len(runs)} runs')
    return runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gguf', default='cache/gguf/LFM3-1.7B-Q4_K_M.gguf')
    ap.add_argument('--meta', default='cache/lfm3/meta.json')
    ap.add_argument('--bin', default='build/llama_greedy')
    ap.add_argument('--prompts', type=int, default=3)
    ap.add_argument('--steps', type=int, default=24)
    ap.add_argument('--out', default='docs/results/demo-transcript.md')
    args = ap.parse_args()
    meta = json.loads(Path(args.meta).read_text(encoding='utf-8'))
    prompts = meta['prompts'][:args.prompts]
    dense = run(args.bin, args.gguf, args.steps, prompts, screen=False)
    screen = run(args.bin, args.gguf, args.steps, prompts, screen=True)
    same = [d['tokens'] == s['tokens'] for d, s in zip(dense, screen)]
    if not all(same):
        raise SystemExit('validation failed: screened tokens differ from dense')
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(
        snapshot_download(meta['model'], revision=meta['revision'], cache_dir='cache/hf',
                          allow_patterns=['tokenizer.json', 'tokenizer_config.json',
                                          'special_tokens_map.json', 'config.json',
                                          'generation_config.json', 'model.safetensors']),
        local_files_only=True)
    lines = [
        '# CertHead demo transcript — stock vs screened llama.cpp',
        '',
        f"Official `LFM3-1.7B-Q4_K_M.gguf` (revision `cd0c74c575b5c416f3011b5b4c298077f26ca8c2`),",
        f"pinned llama.cpp `e922afc6eaafefa3aafe1ef5a806643171b46841` with the CertHead patch",
        f"(`CERTHEAD_SCREEN=1`). {args.prompts} prompts x {args.steps} greedy steps; the screened",
        'run reads the same file, screens the tied Q6_K head and rescores the survivors with',
        "llama.cpp's own Q6_K x Q8_K kernel.",
        '',
    ]
    for i, (d, s) in enumerate(zip(dense, screen)):
        lines += [
            f"## Prompt {i + 1}",
            '',
            '```',
            prompts[i],
            '```',
            '',
            f"- dense: {tok.decode(d['tokens'])!r}",
            f"- screened: {tok.decode(s['tokens'])!r}",
            f"- identical token IDs: {d['tokens'] == s['tokens']} ({len(d['tokens'])} tokens)",
            '',
        ]
    lines += [
        'All screened runs returned the stock greedy token sequence.',
        '',
    ]
    Path(args.out).write_text('\n'.join(lines), encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
