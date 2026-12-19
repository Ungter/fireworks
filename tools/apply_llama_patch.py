"""Apply the CertHead screening patch to a pinned llama.cpp checkout (roadmap step 6).

Copies tools/llama_patch/certhead-screen.{h,cpp} into <llama>/src, hooks the LFM3
output head (src/models/lfm3.cpp) behind CERTHEAD_SCREEN, adds the greedy-only
sampler guard in src/llama-sampler.cpp and the new source to src/CMakeLists.txt.
Verifies the checkout HEAD is the pinned commit. Idempotent; re-run after a fresh
clone.

Usage: python tools/apply_llama_patch.py [--llama ~/llama.cpp]
"""
import argparse
import shutil
import subprocess
from pathlib import Path

PINNED = 'e922afc6eaafefa3aafe1ef5a806643171b46841'

LFM3_INCLUDE_OLD = '#include "models.h"\n#include "../llama-memory-hybrid-iswa.h"\n'
LFM3_INCLUDE_NEW = '#include "models.h"\n#include "../llama-memory-hybrid-iswa.h"\n#include "../certhead-screen.h"\n'
LFM3_HOOK_OLD = '    cur = build_lora_mm(model.output, cur);\n    cb(cur, "result_output", -1);\n'
LFM3_HOOK_NEW = (
    '    ggml_tensor * certhead_out = nullptr;\n'
    '    if (certhead_screen_enabled() &&\n'
    '        (loras == nullptr || loras->empty()) &&\n'
    '        get_weight_scale(model.output) == nullptr &&\n'
    '        get_input_scale(model.output) == nullptr &&\n'
    '        (hdmd == nullptr || hdmd->rot.find(model.output) == hdmd->rot.end())) {\n'
    '        certhead_out = certhead_screen_build(ctx0, cur, model.output);\n'
    '    }\n'
    '    cur = certhead_out != nullptr ? certhead_out : build_lora_mm(model.output, cur);\n'
    '    cb(cur, "result_output", -1);\n'
)
SAMPLER_INCLUDE_OLD = '#include "llama-grammar.h"\n'
SAMPLER_INCLUDE_NEW = '#include "llama-grammar.h"\n#include "certhead-screen.h"\n'
SAMPLER_ANCHOR = '    const llama_model * model = llama_get_model(ctx);\n'
SAMPLER_GUARD = (
    '    if (certhead_screen_enabled()) {\n'
    '        // CERTHEAD_SCREEN=1 writes a winner-only logits row (certified score at the\n'
    '        // chosen token, -inf elsewhere): only greedy-equivalent chains are valid.\n'
    '        auto certhead_sampler_ok = [](const llama_sampler * s) {\n'
    '            const char * n = llama_sampler_name(s);\n'
    '            if (n == nullptr) return false;\n'
    '            return std::strcmp(n, "greedy") == 0 || std::strcmp(n, "dist") == 0 ||\n'
    '                   std::strcmp(n, "temp") == 0 || std::strcmp(n, "top_k") == 0 ||\n'
    '                   std::strcmp(n, "top_p") == 0 || std::strcmp(n, "min_p") == 0 ||\n'
    '                   std::strcmp(n, "top_n_sigma") == 0;\n'
    '        };\n'
    '        if (smpl->iface == &llama_sampler_chain_i) {\n'
    '            auto * chain = (llama_sampler_chain *) smpl->ctx;\n'
    '            for (const auto & node : chain->samplers) {\n'
    '                if (!certhead_sampler_ok(node.ptr)) {\n'
    '                    throw std::runtime_error(std::string("CERTHEAD_SCREEN=1 is greedy-only: unsupported sampler \'") + llama_sampler_name(node.ptr) + "\'");\n'
    '                }\n'
    '            }\n'
    '        } else if (!certhead_sampler_ok(smpl)) {\n'
    '            throw std::runtime_error(std::string("CERTHEAD_SCREEN=1 is greedy-only: unsupported sampler \'") + llama_sampler_name(smpl) + "\'");\n'
    '        }\n'
    '    }\n'
)


def head_of(llama):
    try:
        return subprocess.run(['git', '-C', str(llama), 'rev-parse', 'HEAD'], capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--llama', default=str(Path.home() / 'llama.cpp'))
    ap.add_argument('--repo', default=str(Path(__file__).resolve().parent.parent))
    ap.add_argument('--allow-other-commit', action='store_true')
    args = ap.parse_args()
    llama = Path(args.llama)
    repo = Path(args.repo)
    if not (llama / 'src' / 'models' / 'lfm3.cpp').exists():
        raise SystemExit(f'not a llama.cpp checkout: {llama} (pinned {PINNED})')
    head = head_of(llama)
    if head != PINNED and not args.allow_other_commit:
        raise SystemExit(f'checkout HEAD is {head}, expected the pinned {PINNED} '
                         f'(pass --allow-other-commit to override)')
    for name in ('certhead-screen.h', 'certhead-screen.cpp'):
        shutil.copyfile(repo / 'tools' / 'llama_patch' / name, llama / 'src' / name)

    p = llama / 'src' / 'models' / 'lfm3.cpp'
    s = p.read_text(encoding='utf-8')
    if 'certhead-screen.h' not in s:
        if LFM3_INCLUDE_OLD not in s or LFM3_HOOK_OLD not in s:
            raise SystemExit('lfm3.cpp anchors not found')
        s = s.replace(LFM3_INCLUDE_OLD, LFM3_INCLUDE_NEW, 1)
        s = s.replace(LFM3_HOOK_OLD, LFM3_HOOK_NEW, 1)
        p.write_text(s, encoding='utf-8')

    p = llama / 'src' / 'llama-sampler.cpp'
    s = p.read_text(encoding='utf-8')
    if 'certhead-screen.h' not in s:
        if SAMPLER_INCLUDE_OLD not in s or SAMPLER_ANCHOR not in s:
            raise SystemExit('llama-sampler.cpp anchors not found')
        s = s.replace(SAMPLER_INCLUDE_OLD, SAMPLER_INCLUDE_NEW, 1)
        s = s.replace(SAMPLER_ANCHOR, SAMPLER_GUARD + SAMPLER_ANCHOR, 1)
        p.write_text(s, encoding='utf-8')

    p = llama / 'src' / 'CMakeLists.txt'
    s = p.read_text(encoding='utf-8')
    if 'certhead-screen.cpp' not in s:
        old = 'set(LLAMA_CORE_SOURCES\n    llama.cpp\n'
        if old not in s:
            raise SystemExit('CMakeLists core sources not found')
        s = s.replace(old, 'set(LLAMA_CORE_SOURCES\n    certhead-screen.cpp\n    llama.cpp\n', 1)
        p.write_text(s, encoding='utf-8')
    print(f'patched {llama} at pinned llama.cpp {PINNED}')


if __name__ == '__main__':
    main()
