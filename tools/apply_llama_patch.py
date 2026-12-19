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
    '        certhead_out = certhead_screen_build(ctx0, cur, model.output, &model.certhead_state);\n'
    '    }\n'
    '    cur = certhead_out != nullptr ? certhead_out : build_lora_mm(model.output, cur);\n'
    '    cb(cur, "result_output", -1);\n'
)
MODEL_INCLUDE_OLD = '#include <map>\n'
MODEL_INCLUDE_NEW = '#include <map>\n#include <memory>\n'
MODEL_ANCHOR = '    // see llama_model_set_attn_rot\n    bool attn_rot = true;\n'
MODEL_SLOT = (
    '    // see llama_model_set_attn_rot\n'
    '    bool attn_rot = true;\n'
    '\n'
    '    // CertHead screening state (tools/llama_patch): created once, freed with the model\n'
    '    mutable std::shared_ptr<void> certhead_state;\n'
)
SAMPLER_ANCHOR = '    const int n_vocab = llama_vocab_n_tokens(vocab);\n'
SAMPLER_GUARD = (
    '    const int n_vocab = llama_vocab_n_tokens(vocab);\n'
    '\n'
    '    {\n'
    '        // CertHead screening writes a winner-only logits row (one finite entry, -inf\n'
    '        // elsewhere). That row is only valid for a pure greedy sampler: reject any\n'
    '        // other sampler chain when the row is winner-only (data-driven, no env flag).\n'
    '        const float * certhead_row = llama_get_logits_ith(ctx, idx);\n'
    '        if (certhead_row != nullptr) {\n'
    '            int certhead_finite = 0;\n'
    '            for (int i = 0; i < n_vocab && certhead_finite < 2; i++) {\n'
    '                if (certhead_row[i] > -1e30f) certhead_finite++;\n'
    '            }\n'
    '            if (certhead_finite == 1) {\n'
    '                bool certhead_greedy_ok = true;\n'
    '                if (smpl->iface == &llama_sampler_chain_i) {\n'
    '                    auto * chain = (llama_sampler_chain *) smpl->ctx;\n'
    '                    for (const auto & node : chain->samplers) {\n'
    '                        const char * n = llama_sampler_name(node.ptr);\n'
    '                        if (n == nullptr || std::strcmp(n, "greedy") != 0) certhead_greedy_ok = false;\n'
    '                    }\n'
    '                } else {\n'
    '                    const char * n = llama_sampler_name(smpl);\n'
    '                    certhead_greedy_ok = n != nullptr && std::strcmp(n, "greedy") == 0;\n'
    '                }\n'
    '                if (!certhead_greedy_ok) {\n'
    '                    throw std::runtime_error("CertHead screened logits are winner-only: only a pure greedy sampler is supported");\n'
    '                }\n'
    '            }\n'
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
    if 'CertHead screened logits are winner-only' not in s:
        if SAMPLER_ANCHOR not in s:
            raise SystemExit('llama-sampler.cpp anchor not found')
        s = s.replace(SAMPLER_ANCHOR, SAMPLER_GUARD, 1)
        p.write_text(s, encoding='utf-8')

    p = llama / 'src' / 'llama-model.h'
    s = p.read_text(encoding='utf-8')
    if 'certhead_state' not in s:
        if MODEL_ANCHOR not in s:
            raise SystemExit('llama-model.h anchor not found')
        s = s.replace(MODEL_ANCHOR, MODEL_SLOT, 1)
        if MODEL_INCLUDE_OLD in s and MODEL_INCLUDE_NEW not in s:
            s = s.replace(MODEL_INCLUDE_OLD, MODEL_INCLUDE_NEW, 1)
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
