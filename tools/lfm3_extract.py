"""Extract the LFM3-1.7B baseline fixtures (roadmap step 1).

Runs LiquidAI/LFM3-1.7B (pinned revision) on CPU: FP32 body, tied BF16
embedding/output head (128000 x 2048, bias-free). Greedy decoding without
sampling or penalties; the reference token at each step is the argmax of
torch.mv over the FP32 head (the same reference convention as tools/extract.py).

Writes to <out>/:
  head.bf16.bin    tied BF16 head bits (uint16, row-major, v*d)
  vectors.f32      hidden vectors (float32, positions*d)
  tokens.i32       reference greedy token ids (positions)
  meta.json        model, revision, prompts, prompt ids, steps, positions

Usage: python tools/lfm3_extract.py [--steps 24] [--cache cache/hf] [--out cache/lfm3]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

REPO = 'LiquidAI/LFM3-1.7B'
REVISION = 'f72dfe953f534820b0cbbbff63b003fd2d43ced5'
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


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--steps', type=int, default=24)
    ap.add_argument('--cache', default='cache/hf')
    ap.add_argument('--out', default='cache/lfm3')
    args = ap.parse_args()
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    path = Path(snapshot_download(REPO, revision=REVISION, cache_dir=args.cache,
                                  allow_patterns=['model.safetensors', 'config.json', 'tokenizer.json',
                                                  'tokenizer_config.json', 'special_tokens_map.json',
                                                  'generation_config.json']))
    torch.set_num_threads(24)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True, dtype=torch.float32).eval()
    base = model.model
    proj = model.get_output_embeddings()
    assert proj.bias is None, 'the LFM3 head is bias-free'
    head_w = proj.weight.detach().to(torch.float32).contiguous()
    v, d = head_w.shape
    assert (v, d) == (128000, 2048), (v, d)
    bits = head_w.numpy().view(np.uint32)
    assert not np.any(bits & 0xFFFF), 'the tied head is BF16-exact'
    packed = (bits >> 16).astype(np.uint16)
    print(f'LFM3-1.7B: tied BF16 head {v}x{d}, bias-free, {packed.nbytes / 1e6:.1f} MB')

    prompt_ids = [tokenizer(s, return_tensors='pt').input_ids for s in PROMPTS]
    vectors, ref_tokens = [], []
    for pi, ids in enumerate(prompt_ids):
        cache, cur = None, ids
        for _ in range(args.steps):
            out = base(input_ids=cur, past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            h = out.last_hidden_state[0, -1].to(torch.float32).contiguous()
            token = int(torch.mv(head_w, h).argmax())
            vectors.append(h.numpy().astype(np.float32))
            ref_tokens.append(token)
            cur = torch.tensor([[token]])
        print(f'prompt {pi + 1}/{len(prompt_ids)}: {ref_tokens[-1]}', flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'head.bf16.bin').write_bytes(packed.tobytes())
    np.ascontiguousarray(np.stack(vectors)).astype(np.float32).tofile(out / 'vectors.f32')
    np.asarray(ref_tokens, dtype=np.int32).tofile(out / 'tokens.i32')
    meta = {
        'model': REPO, 'revision': REVISION, 'v': int(v), 'd': int(d),
        'packing': 'bf16', 'tied': True, 'steps': args.steps, 'prompts': PROMPTS,
        'promptIds': [list(map(int, ids[0])) for ids in prompt_ids],
        'positions': len(ref_tokens), 'tokens': ref_tokens,
    }
    (out / 'meta.json').write_text(json.dumps(meta), encoding='utf-8')
    print(f'wrote {len(ref_tokens)} positions to {out}')


if __name__ == '__main__':
    main()
