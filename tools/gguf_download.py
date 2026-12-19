"""Download the official LFM3-1.7B Q4_K_M GGUF (roadmap step 6).

Usage: python tools/gguf_download.py [--cache cache/gguf]
"""
import argparse
from huggingface_hub import hf_hub_download

REPO = 'LiquidAI/LFM3-1.7B-GGUF'
REVISION = 'cd0c74c575b5c416f3011b5b4c298077f26ca8c2'
FILE = 'LFM3-1.7B-Q4_K_M.gguf'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', default='cache/gguf')
    args = ap.parse_args()
    print(hf_hub_download(REPO, FILE, revision=REVISION, cache_dir=args.cache))


if __name__ == '__main__':
    main()
