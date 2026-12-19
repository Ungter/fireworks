"""LFM3-1.7B with a simulated packed INT4 body (roadmap step 1).

Loads the pinned LFM3-1.7B checkpoint, quantizes every body `torch.nn.Linear`
weight per-row symmetric to INT4 (scale = row amax / 7, round, dequantize — the
same simulation as `body_replay` in experiments/certhead.py), then runs the same
16 prompts x 24 greedy steps as tools/lfm3_extract.py with the tied BF16 head.
Writes vectors.f32, tokens.i32, meta.json to <out> (default cache/lfm3-int4).

This measures how much a changed body changes the head's input and the greedy
decisions; it is a simulation, not a packed kernel.

Usage: python tools/lfm3_int4_body.py [--steps 24] [--cache cache/hf] [--out cache/lfm3-int4]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from lfm3_extract import PROMPTS, REPO, REVISION


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--steps', type=int, default=24)
    ap.add_argument('--cache', default='cache/hf')
    ap.add_argument('--out', default='cache/lfm3-int4')
    ap.add_argument('--bits', type=int, default=4)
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
    limit = 2 ** (args.bits - 1) - 1
    layers = 0
    with torch.no_grad():
        for layer in base.modules():
            if isinstance(layer, torch.nn.Linear):
                w = layer.weight
                scale = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-20) / limit
                w.copy_((w / scale).round().clamp(-limit, limit) * scale)
                layers += 1
    proj = model.get_output_embeddings()
    assert proj.bias is None
    head_w = proj.weight.detach().to(torch.float32).contiguous()
    v, d = head_w.shape
    print(f'LFM3-1.7B INT4-simulated body: {layers} linear layers quantized (limit {limit})', flush=True)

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
    np.ascontiguousarray(np.stack(vectors)).astype(np.float32).tofile(out / 'vectors.f32')
    np.asarray(ref_tokens, dtype=np.int32).tofile(out / 'tokens.i32')
    meta = {
        'model': REPO, 'revision': REVISION, 'v': int(v), 'd': int(d),
        'packing': 'bf16', 'tied': True, 'steps': args.steps, 'prompts': PROMPTS,
        'promptIds': [list(map(int, ids[0])) for ids in prompt_ids],
        'positions': len(ref_tokens), 'tokens': ref_tokens,
        'body': f'simulated INT{args.bits} (per-row symmetric, limit {limit}, {layers} linear layers)',
    }
    (out / 'meta.json').write_text(json.dumps(meta), encoding='utf-8')
    print(f'wrote {len(ref_tokens)} positions to {out}')


if __name__ == '__main__':
    main()
