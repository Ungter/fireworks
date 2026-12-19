#!/usr/bin/env bash
# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
#
# Reproduce the CertHead machine-checked proofs without bootstrapping Rattle.
#
# Needs: x86-64 Linux (or WSL2), git, curl, Bazelisk (as `bazel`), ~10 GB disk,
# network. The Rattle checkout is pinned to commit 3237c1496 (public repo
# https://github.com/anthropics/rattle); the `antt` checker and `rattle`
# compiler come from this repo's `proof-binaries` release (built from the same
# commit), so no 4-6 h bootstrap is needed.
#
#   proof/reproduce.sh [workdir]     # default: ./proof-work
#
# What it checks:
#   1. proof/math     (AnTT)   - the row-bound arithmetic and the FMA reference model
#   2. proof/certhead (Rattle) - the selection layer crate (build + tests)
#
# Trust note: `antt` and `rattle` are trusted binaries, the same trust Rattle's
# own bootstrap has (its final compiler is not verified). To rebuild the
# compiler from source instead, run the Rattle bootstrap (4-6 h), or
# `bootstrap.sh <given compiler>` with the release binary (much faster).
set -euo pipefail

here=$(cd "$(dirname "$0")/.." && pwd)
work=${1:-$here/proof-work}
commit=3237c1496bb7566637d2bacf51c67d8c984d4e56
rel=${PROOF_BINARIES_URL:-https://github.com/Ungter/fireworks/releases/download/proof-binaries}

mkdir -p "$work"
work=$(cd "$work" && pwd)

if [ ! -d "$work/rattle/.git" ]; then
  echo "== cloning Rattle at $commit"
  git clone --quiet https://github.com/anthropics/rattle.git "$work/rattle"
  git -C "$work/rattle" fetch --quiet --depth 1 origin "$commit"
  git -C "$work/rattle" checkout --quiet FETCH_HEAD
fi

if [ ! -x "$work/bin/antt" ] || [ ! -x "$work/rattle/rattle/build/rattle" ]; then
  echo "== downloading the proof-check binaries (release proof-binaries)"
  mkdir -p "$work/bin"
  curl -fsSL -o "$work/bin/antt" "$rel/antt"
  curl -fsSL -o "$work/bin/rattle" "$rel/rattle"
  curl -fsSL -o "$work/bin/SHA256SUMS" "$rel/SHA256SUMS"
  chmod +x "$work/bin/antt" "$work/bin/rattle"
  (cd "$work/bin" && sha256sum -c SHA256SUMS)
  mkdir -p "$work/rattle/rattle/build"
  cp "$work/bin/rattle" "$work/rattle/rattle/build/rattle"
fi

echo "== proof/math: AnTT check (row-bound arithmetic + FMA reference model)"
mkdir -p "$work/rattle/rattle/examples/certhead-math"
cp -r "$here/proof/math/." "$work/rattle/rattle/examples/certhead-math/"
(cd "$work/rattle/rattle/examples/certhead-math" && "$work/bin/antt" check src)

echo "== proof/certhead: Rattle crate (selection layer)"
mkdir -p "$work/rattle/rattle/examples/certhead"
cp -r "$here/proof/certhead/." "$work/rattle/rattle/examples/certhead/"
cd "$work/rattle/rattle"
bazel build //examples/certhead:certhead
bazel test //examples/certhead:certhead_test

echo "== done: AnTT check and Rattle build/test passed"
