"""Extract browser artifacts for the CertHead demo from pinned public models.

Usage:
  python tools/extract.py                    # Pythia-14M: end-to-end demo set
  python tools/extract.py --model smollm2    # SmolLM2-135M: replay-only set

Writes web/public/artifacts/<slug>/:
  meta.json           model, config, section map, fixture index, shortlist
  head.packed.bin     original head rows packed FP16/BF16 (uint16, row-major)
  head.i8.bin         INT8 proxy codes (int8, row-major)
  head.norms.f64.bin  v*4 float64 per row: scale, original, approx, error
  fixtures.bin        hidden vectors (f32) + reference token ids (i32)
  body.packed.bin     transformer body tensors (pythia only), fp16, exact
  vocab.json/merges.txt + tokenizer fixtures (pythia only)

Everything the demo asserts locally is derived from these files; the reference
tokens come from torch.mv argmax over the FP32 head (the experiment log records
0 disagreements between that and the packed C++ scorer on these fixtures).
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

SLACK = 1.0000000001
X_LIMIT = 16383
BITS = 8
LIMIT = 2 ** (BITS - 1) - 1  # 127
SHORTLIST = 32

MODELS = {
    'pythia': dict(
        repo='EleutherAI/pythia-14m',
        # current main; the hash recorded in experiments/certhead.py (…29226…)
        # no longer resolves — the repo was re-uploaded in 2026-02
        revision='cf967c0a9a04383db6f7b1108d86b2962634b4ac',
        bf16=False, steps=24, body=True),
    'smollm2': dict(
        repo='HuggingFaceTB/SmolLM2-135M',
        revision='93efa2f097d58c2a74874c7e644dbc9b0cee75a2',
        bf16=True, steps=24, body=False),
}

PROMPTS = [
    'The capital of France is', '1, 1, 2, 3, 5, 8,', 'def binary_search(values, key):\n    ',
    'A wave travels through water at', 'SELECT country, COUNT(*) FROM orders',
    'Once upon a time in a small town,', 'La bibliothèque est ouverte du lundi au',
    'The following JSON describes a book:\n{', 'Q: What is thirteen times seven?\nA:',
    'On the next page you will find', 'The primary cause of this error is',
    'In a mixing bowl, combine', 'for (int i = 0; i < n; ++i) {',
    '2021-01-01\n2021-01-02\n2021-01-03\n', '東京は日本の',
    'The quick brown fox jumps over the',
]

TOKENIZER_FIXTURES = [
    '', ' ', 'hello world', 'Hello World', '1234', '  multiple   spaces  ',
    "don't can't we're I'll they've he'd it's", 'def f(x):\n    return x * 2\n',
    'SELECT a FROM t WHERE x = 1;', '東京は日本の', 'La bibliothèque est ouverte',
    'aaaaaa bbb c', '\n\n\n', 'tab\there', '3.14159265358979',
    *PROMPTS,
]


def quantize_rows(w32, limit):
    """Port of quantize() in experiments/certhead.cpp: int codes + certified norms."""
    x = w32.astype(np.float64)
    ax = np.abs(x)
    if not (np.all(ax <= 2 ** 20) and np.all((ax == 0) | (ax >= 2 ** -40))):
        raise ValueError('weights outside supported range')
    peak = ax.max(axis=1)
    scale = np.where(peak > 0, (peak / limit).astype(np.float32).astype(np.float64), 1.0)
    code = np.rint(x / scale[:, None])
    code = np.clip(code, -limit, limit).astype(np.int64)
    approx = scale[:, None] * code
    resid = x - approx
    original = np.sqrt(np.einsum('ij,ij->i', x, x)) * SLACK
    approxn = np.sqrt(np.einsum('ij,ij->i', approx, approx)) * SLACK
    error = np.sqrt(np.einsum('ij,ij->i', resid, resid)) * SLACK
    return code.astype(np.int8), np.stack([scale, original, approxn, error], axis=1)


def quantize_vector(x32, limit=X_LIMIT):
    """Single-vector quantization (the activation side of the bound)."""
    x = x32.astype(np.float64)
    ax = np.abs(x)
    if not (np.all(ax <= 2 ** 20) and np.all((ax == 0) | (ax >= 2 ** -40))):
        raise ValueError('activation outside supported range')
    peak = ax.max()
    scale = float(np.float32(peak / limit)) if peak > 0 else 1.0
    code = np.clip(np.rint(x / scale), -limit, limit).astype(np.int64)
    approx = scale * code
    resid = x - approx
    return (code, scale,
            float(np.sqrt(np.dot(x, x)) * SLACK),
            float(np.sqrt(np.dot(approx, approx)) * SLACK),
            float(np.sqrt(np.dot(resid, resid)) * SLACK))


def pack_head(w32, bf16):
    if bf16:
        bits = np.ascontiguousarray(w32).view(np.uint32)
        if np.any(bits & 0xFFFF):
            raise ValueError('head weights are not BF16-exact')
        return (bits >> 16).astype(np.uint16)
    h16 = w32.astype(np.float16)
    if not np.array_equal(h16.astype(np.float32), w32):
        raise ValueError('head weights are not FP16-exact')
    return np.ascontiguousarray(h16).view(np.uint16)


@torch.inference_mode()
def extract(slug, spec, cache_dir, out_dir):
    path = Path(snapshot_download(
        spec['repo'], revision=spec['revision'], cache_dir=cache_dir, token=False,
        allow_patterns=['model.safetensors', 'config.json', 'tokenizer.json',
                        'tokenizer_config.json', 'special_tokens_map.json',
                        'merges.txt', 'vocab.json']))
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, use_safetensors=True,
        dtype=torch.float32, attn_implementation='eager').eval()
    torch.set_num_threads(1)
    body = model.base_model
    projection = model.get_output_embeddings()
    assert projection.bias is None
    head_w = projection.weight.detach().to(torch.float32).contiguous().numpy()
    v, d = head_w.shape
    print(f'{slug}: head {v}x{d}, packing {"bf16" if spec["bf16"] else "fp16"}')

    packed = pack_head(head_w, spec['bf16'])
    codes, norms = quantize_rows(head_w, LIMIT)

    # Fixtures: per-step hidden vectors and torch reference tokens.
    prompt_ids = [tokenizer(s, return_tensors='pt').input_ids for s in PROMPTS]
    vectors, ref_tokens, bounds = [], [], [0]
    prompt_id_flat, prompt_id_bounds = [], [0]
    for ids in prompt_ids:
        prompt_id_flat.extend(int(t) for t in ids[0])
        prompt_id_bounds.append(len(prompt_id_flat))
        cache, cur = None, ids
        for _ in range(spec['steps']):
            out = body(input_ids=cur, past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            h = out.last_hidden_state[0, -1].detach().to(torch.float32).contiguous().numpy()
            token = int(torch.mv(torch.from_numpy(head_w), torch.from_numpy(h)).argmax())
            vectors.append(h)
            ref_tokens.append(token)
            cur = torch.tensor([[token]])
        bounds.append(len(ref_tokens))
    positions = len(ref_tokens)
    print(f'{slug}: {positions} positions from {len(PROMPTS)} prompts')

    # Static shortlist: top token ids by mean proxy center over all fixtures.
    mean_center = np.zeros(v)
    for hv in vectors:
        code_x, scale_x, _, _, _ = quantize_vector(hv)
        dots = codes.astype(np.int64) @ code_x.astype(np.int64)
        mean_center += dots * (scale_x * norms[:, 0])
    mean_center /= len(vectors)
    shortlist = np.argsort(-mean_center)[:SHORTLIST].astype(int).tolist()

    dest = out_dir / slug
    dest.mkdir(parents=True, exist_ok=True)
    meta = {
        'slug': slug, 'model': spec['repo'], 'revision': spec['revision'],
        'v': int(v), 'd': int(d), 'packing': 'bf16' if spec['bf16'] else 'fp16',
        'steps': spec['steps'], 'prompts': PROMPTS, 'shortlist': shortlist,
        'fixtures': {
            'positions': positions,
            'vectorBytes': positions * d * 4,
            'tokenBounds': bounds,
            'promptIdFlat': prompt_id_flat,
            'promptIdBounds': prompt_id_bounds,
            'tokens': ref_tokens,
        },
    }

    vecs = np.ascontiguousarray(np.stack(vectors).astype(np.float32))
    fixtures = vecs.tobytes() + np.asarray(ref_tokens, dtype=np.int32).tobytes()
    (dest / 'head.packed.bin').write_bytes(packed.tobytes())
    (dest / 'head.i8.bin').write_bytes(codes.tobytes())
    (dest / 'head.norms.f64.bin').write_bytes(norms.astype(np.float64).tobytes())
    (dest / 'fixtures.bin').write_bytes(fixtures)

    if spec['body']:
        entries, blob = [], bytearray()
        for name, t in body.state_dict().items():
            arr = t.detach().to(torch.float32).contiguous().numpy()
            h16 = arr.astype(np.float16)
            if np.array_equal(h16.astype(np.float32), arr):
                data, dtype = h16.tobytes(), 'f16'
            else:
                data, dtype = arr.astype(np.float32).tobytes(), 'f32'
            entries.append({'name': name, 'shape': list(arr.shape), 'dtype': dtype,
                            'offset': len(blob), 'bytes': len(data)})
            blob += data
        (dest / 'body.packed.bin').write_bytes(blob)
        cfg = model.config
        meta['body'] = {
            'file': 'body.packed.bin', 'tensors': entries,
            'config': {
                'hidden_size': cfg.hidden_size,
                'num_attention_heads': cfg.num_attention_heads,
                'num_hidden_layers': cfg.num_hidden_layers,
                'intermediate_size': cfg.intermediate_size,
                'rotary_pct': cfg.rotary_pct,
                'rotary_emb_base': cfg.rotary_emb_base,
                'layer_norm_eps': cfg.layer_norm_eps,
                'use_parallel_residual': cfg.use_parallel_residual,
                'vocab_size': cfg.vocab_size,
            },
        }
        # the repo ships only the fast tokenizer.json; pull vocab + merges out of it
        tok = json.loads((path / 'tokenizer.json').read_text(encoding='utf-8'))
        assert tok['model']['type'] == 'BPE' and not tok['pre_tokenizer'].get('add_prefix_space')
        (dest / 'vocab.json').write_text(json.dumps(tok['model']['vocab'], ensure_ascii=False), encoding='utf-8')
        (dest / 'merges.txt').write_text('\n'.join(tok['model']['merges']) + '\n', encoding='utf-8')
        meta['tokenizer'] = {
            'vocabFile': 'vocab.json', 'mergesFile': 'merges.txt',
            'fixtures': {s: tokenizer(s).input_ids for s in TOKENIZER_FIXTURES},
            'added': [
                {'id': a['id'], 'content': a['content'], 'special': bool(a.get('special', False))}
                for a in tok.get('added_tokens', [])
            ],
        }
    else:
        meta['tokenStrings'] = [tokenizer.decode([t]) for t in ref_tokens]

    (dest / 'meta.json').write_text(json.dumps(meta), encoding='utf-8')
    total = sum(f.stat().st_size for f in dest.iterdir())
    print(f'{slug}: wrote {total / 1e6:.1f} MB to {dest}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', action='append', choices=MODELS, default=None)
    parser.add_argument('--cache', type=Path, default=Path('cache'))
    parser.add_argument('--out', type=Path, default=Path('web/public/artifacts'))
    args = parser.parse_args()
    for slug in args.model or ['pythia']:
        extract(slug, MODELS[slug], args.cache, args.out)


if __name__ == '__main__':
    main()
