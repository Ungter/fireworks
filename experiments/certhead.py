"""Batch-one CPU greedy-head experiment. See certified-greedy-report.md for commands."""
import argparse
import ctypes as ct
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

MODELS = {
    'Qwen/Qwen2.5-0.5B': ('060db6499f32faf8b98477b0a26969ef7d8b9987', True),
    'EleutherAI/pythia-14m': ('cf967c0a9a04383db6f7b1108d86b2962634b4ac', False),
    'HuggingFaceTB/SmolLM2-135M': ('93efa2f097d58c2a74874c7e644dbc9b0cee75a2', True),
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


def library(path):
    lib = ct.CDLL(str(path.resolve()))
    lib.create_head.argtypes = [ct.c_void_p] + [ct.c_int] * 4
    lib.create_head.restype = ct.c_void_p
    lib.destroy_head.argtypes = [ct.c_void_p]
    lib.destroy_head.restype = None
    lib.choose.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int, ct.POINTER(ct.c_double)]
    lib.choose.restype = ct.c_int
    return lib


class Head:
    def __init__(self, lib, weights, bf16, bits):
        self.lib = lib
        self.v, self.d = weights.shape
        assert weights.dtype == torch.float32 and weights.is_contiguous() and not weights.is_cuda
        self.ptr = lib.create_head(weights.data_ptr(), self.v, self.d, bf16, bits)
        if not self.ptr:
            raise ValueError('Check input range, packed dtype, shape and MXCSR')

    def choose(self, x, screen=True, audit=None):
        assert x.dtype == torch.float32 and x.numel() == self.d and x.is_contiguous() and not x.is_cuda
        token = self.lib.choose(self.ptr, x.data_ptr(), screen, audit)
        if token < 0:
            raise ValueError('Invalid input, unsupported arithmetic or bound violation')
        return token

    def close(self):
        self.lib.destroy_head(self.ptr)
        self.ptr = None


def test_head(lib):
    rng = torch.Generator().manual_seed(62)
    for bf in (False, True):
        for bits in (4, 8):
            w = torch.randn(128, 128, generator=rng).to(torch.bfloat16 if bf else torch.float16).float()
            w[0] = w[1] = 1
            head = Head(lib, w, bf, bits)
            audit = (ct.c_double * 4)()
            for x in [torch.zeros(128), torch.ones(128), *torch.randn(64, 128, generator=rng)]:
                assert head.choose(x, True, audit) == head.choose(x, False)
            assert head.choose(torch.ones(128), True, audit) == 0 and audit[1] == 2
            assert head.choose(torch.zeros(128), True, audit) == 0 and audit[2] == 1
            for bad in (float('nan'), float('inf'), 2.0**21, 2.0**-41):
                try:
                    head.choose(torch.full((128,), bad))
                except ValueError:
                    continue
                raise AssertionError('bad input accepted')
            head.close()

    # The exact winner is below 32 other proxy scores. Also force a lowest-ID tie
    # in which the best exact row and the proxy seed are different rows.
    w = torch.zeros(512, 128)
    w[1:33, :2] = torch.tensor([0.5, 1.0])
    x = torch.zeros(128)
    x[0] = 1
    for value in (0.5, 0.50390625):
        w[0, 0] = value
        head = Head(lib, w, True, 8)
        assert head.choose(x, True, audit) == head.choose(x, False) == 0
        assert audit[0] == 1 and audit[1] == 33 and not audit[2]
        head.close()

    # Largest supported width, all products at the signed-code extremes.
    w = torch.ones(16, 1024)
    w[1] = -1
    head = Head(lib, w, True, 8)
    assert head.choose(-torch.ones(1024), True, audit) == 1
    head.close()


def decode(body, ids, steps, pick, forced=None):
    cache, vectors, tokens = None, [], []
    for i in range(steps):
        out = body(input_ids=ids, past_key_values=cache, use_cache=True)
        cache = out.past_key_values
        h = out.last_hidden_state[0, -1].contiguous()
        token = pick(h)
        tokens.append(token)
        vectors.append(h)
        ids = torch.tensor([[token if forced is None else forced[i]]])
    return tokens, vectors


def audit_rows(head, vectors, reference):
    info = (ct.c_double * 4)()
    checks = []
    for h, token in zip(vectors, reference):
        assert head.choose(h, True, info) == token, 'winner mismatch'
        checks.append(tuple(info))
    seeds, sizes, fallback, ratios = np.array(checks).T
    return dict(seed_errors=int((seeds != reference).sum()), decision_errors=0,
                row_checks=len(reference)*head.v, max_fraction=round(float(max(ratios)), 6),
                survivors_p50_p95_max=[float(x) for x in np.percentile(sizes, [50, 95, 100])],
                mean_survivors=round(float(sizes.mean()), 2), fallback=int(fallback.sum()),
                mean_refined=round(float(np.where(fallback, head.v + 1, sizes).mean()), 2))


def timed_pair(ref, alt, rounds, steps):
    # Measure complete paired sweeps in alternating order; do not time the offline audit.
    assert ref() == alt()
    samples = [[], []]
    for index in range(rounds):
        results = [None, None]
        for j in ([0, 1] if index % 2 == 0 else [1, 0]):
            start = time.perf_counter_ns()
            results[j] = (ref, alt)[j]()
            samples[j].append(round((time.perf_counter_ns()-start)/1e6/steps, 5))
        assert results[0] == results[1]
    a, b = map(statistics.median, samples)
    return dict(dense_ms=samples[0], screen_ms=samples[1], median_speedup=round(a/b, 4))


def body_replay(body, prompts, head, steps, baseline, bits):
    # Same prefixes, different weights only in transformer linear layers. No speed claim.
    originals = []
    limit = 2**(bits-1)-1
    for layer in body.modules():
        if isinstance(layer, torch.nn.Linear):
            w = layer.weight
            originals.append((w, w.clone()))
            scale = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-20)/limit
            w.copy_((w/scale).round().clamp(-limit, limit)*scale)
    errors, different_prompts = 0, 0
    for i, ids in enumerate(prompts):
        forced = baseline[i*steps:(i+1)*steps]
        obs, _ = decode(body, ids, steps, lambda h: head.choose(h, False), forced)
        errors += sum(a != b for a, b in zip(obs, forced))
        different_prompts += int(obs != forced)
    for w, original in originals:
        w.copy_(original)
    return dict(changed_decisions=errors, affected_prompts=different_prompts, layers=len(originals))


def run(lib, name, args):
    rev, bf = MODELS[name]
    path = snapshot_download(name, revision=rev, cache_dir=args.cache, token=False,
                             local_files_only=not args.download,
                             allow_patterns=['model.safetensors', 'config.json', 'tokenizer.json',
                                             'tokenizer_config.json', 'special_tokens_map.json',
                                             'merges.txt', 'vocab.json'])
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True, use_safetensors=True,
                                                dtype=torch.float32, attn_implementation='eager').eval()
    body = model.base_model
    projection = model.get_output_embeddings()
    assert projection.bias is None
    w = projection.weight.contiguous()
    prompts = [tokenizer(s, return_tensors='pt').input_ids for s in PROMPTS]
    heads = {bits: Head(lib, w, bf, bits) for bits in (8, 4)}
    head = heads[8]
    baseline, vectors = [], []
    for ids in prompts:
        tokens, hs = decode(body, ids, args.steps, lambda h: head.choose(h, False))
        baseline.extend(tokens)
        vectors.extend(hs)
    out = dict(model=name, revision=rev, shape=list(w.shape), prompts=len(prompts),
               steps_per_prompt=args.steps, cpu_threads=torch.get_num_threads(),
               torch_mv_disagreements=sum(torch.mv(w, h).argmax().item() != token
                                          for h, token in zip(vectors, baseline)))
    for bits, candidate in heads.items():
        out[f'w{bits}'] = audit_rows(candidate, vectors, baseline)
    heads[4].close()
    out['head'] = timed_pair(lambda: [head.choose(h, False) for h in vectors],
                             lambda: [head.choose(h) for h in vectors], args.rounds, len(vectors))
    # A separate baseline: optimized FP32 matrix-vector multiply, not the packed reference.
    def mv_sweep():
        return [torch.mv(w, h).argmax().item() for h in vectors]
    mv_sweep()
    out['torch_mv_ms'] = []
    for _ in range(args.rounds):
        start = time.perf_counter_ns()
        mv_sweep()
        out['torch_mv_ms'].append(round((time.perf_counter_ns()-start)/1e6/len(vectors), 5))
    if args.live:
        def generate(screen):
            return [decode(body, ids, args.steps, lambda h: head.choose(h, screen))[0]
                    for ids in prompts]
        out['live'] = timed_pair(lambda: generate(False), lambda: generate(True),
                                 args.live, len(vectors))
    if not args.skip_body:
        for bits in (8, 4):
            out[f'body_w{bits}'] = body_replay(body, prompts, head, args.steps, baseline, bits)
    head.close()
    return out


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lib', type=Path, required=True)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--download', action='store_true', help='fetch pinned public model files')
    parser.add_argument('--model', action='append', choices=MODELS, help='default: Pythia and SmolLM2')
    parser.add_argument('--test-only', action='store_true')
    parser.add_argument('--skip-body', action='store_true')
    parser.add_argument('--steps', type=int, default=24)
    parser.add_argument('--rounds', type=int, default=6)
    parser.add_argument('--live', type=int, default=4, help='live sweeps per path; 0 skips')
    args = parser.parse_args()
    if args.steps < 1 or args.rounds < 1 or args.live < 0:
        parser.error('invalid step or sweep count')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    lib = library(args.lib)
    if not __debug__:
        parser.error('run without -O: validation uses Python assertions')
    test_head(lib)
    if not args.test_only:
        for name in args.model or ['EleutherAI/pythia-14m', 'HuggingFaceTB/SmolLM2-135M']:
            print(json.dumps(run(lib, name, args)), flush=True)


if __name__ == '__main__':
    main()
