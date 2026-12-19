"""Download the pinned LFM3-1.7B text checkpoint (roadmap step 1).

Usage: python tools/lfm3_download.py [--cache cache/hf]
"""
import argparse
from huggingface_hub import snapshot_download

REPO = 'LiquidAI/LFM3-1.7B'
REVISION = 'f72dfe953f534820b0cbbbff63b003fd2d43ced5'
FILES = ['model.safetensors', 'config.json', 'tokenizer.json', 'tokenizer_config.json',
         'special_tokens_map.json', 'generation_config.json']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', default='cache/hf')
    args = ap.parse_args()
    p = snapshot_download(REPO, revision=REVISION, cache_dir=args.cache, allow_patterns=FILES)
    print(p)


if __name__ == '__main__':
    main()
