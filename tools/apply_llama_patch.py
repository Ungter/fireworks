"""Apply the CertHead screening patch to a pinned llama.cpp checkout (roadmap step 6).

Copies tools/llama_patch/certhead-screen.{h,cpp} into <llama>/src, hooks the LFM3
output head (src/models/lfm3.cpp) behind CERTHEAD_SCREEN and adds the new source
to src/CMakeLists.txt. Idempotent; re-run after a fresh clone.

Usage: python tools/apply_llama_patch.py [--llama ~/llama.cpp]
"""
import argparse
import shutil
from pathlib import Path

PINNED = 'e922afc6eaafefa3aafe1ef5a806643171b46841'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--llama', default=str(Path.home() / 'llama.cpp'))
    ap.add_argument('--repo', default=str(Path(__file__).resolve().parent.parent))
    args = ap.parse_args()
    llama = Path(args.llama)
    repo = Path(args.repo)
    if not (llama / 'src' / 'models' / 'lfm3.cpp').exists():
        raise SystemExit(f'not a llama.cpp checkout: {llama} (pinned {PINNED})')
    for name in ('certhead-screen.h', 'certhead-screen.cpp'):
        shutil.copyfile(repo / 'tools' / 'llama_patch' / name, llama / 'src' / name)
    p = llama / 'src' / 'models' / 'lfm3.cpp'
    s = p.read_text(encoding='utf-8')
    if 'certhead-screen.h' not in s:
        s = s.replace('#include "models.h"\n#include "../llama-memory-hybrid-iswa.h"\n',
                      '#include "models.h"\n#include "../llama-memory-hybrid-iswa.h"\n#include "../certhead-screen.h"\n', 1)
        old = '    cur = build_lora_mm(model.output, cur);\n    cb(cur, "result_output", -1);\n'
        new = ('    if (certhead_screen_enabled()) {\n'
               '        cur = certhead_screen_build(ctx0, cur, model.output);\n'
               '    } else {\n'
               '        cur = build_lora_mm(model.output, cur);\n'
               '    }\n'
               '    cb(cur, "result_output", -1);\n')
        if old not in s:
            raise SystemExit('lfm3.cpp output hook not found')
        s = s.replace(old, new, 1)
        p.write_text(s, encoding='utf-8')
    p = llama / 'src' / 'CMakeLists.txt'
    s = p.read_text(encoding='utf-8')
    if 'certhead-screen.cpp' not in s:
        old = 'set(LLAMA_CORE_SOURCES\n    llama.cpp\n'
        if old not in s:
            raise SystemExit('CMakeLists core sources not found')
        s = s.replace(old, 'set(LLAMA_CORE_SOURCES\n    certhead-screen.cpp\n    llama.cpp\n', 1)
        p.write_text(s, encoding='utf-8')
    print(f'patched {llama} (pinned llama.cpp {PINNED})')


if __name__ == '__main__':
    main()
