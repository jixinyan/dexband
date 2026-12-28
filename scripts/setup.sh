#!/usr/bin/env bash
# Fetch the three upstream projects dexband builds on, at the exact versions it was tested with,
# and install the first two in environments of their own (they need other MuJoCo versions and are called as subprocesses).
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
DEPS=${DEXBAND_DEPS:-$ROOT/third_party}
mkdir -p "$DEPS"

fetch() { # name url commit [sparse path]
  local dir=$DEPS/$1
  [ -e "$dir/.fetched-$3" ] && { echo "$1: already there"; return; }
  [ -d "$dir/.git" ] || git init -q "$dir"
  git -C "$dir" remote get-url origin >/dev/null 2>&1 || git -C "$dir" remote add origin "$2"
  if [ -n "${4:-}" ]; then git -C "$dir" sparse-checkout set "$4"; fi
  git -C "$dir" fetch -q --depth 1 --filter=blob:none origin "$3"
  git -C "$dir" checkout -q FETCH_HEAD
  touch "$dir/.fetched-$3"
  echo "$1: $3"
}

# LeanRetarget 1.0.0, the release under the MIT license. Later commits have another license: read it before moving this pin.
fetch lean-retarget https://github.com/lean-retarget/lean-retarget.git 20283a31ed67e23d8f80b4c9454dbcf3bedbf9e5
# The benchmark whose task format LeanRetarget reads (Apache-2.0).
fetch h2r-bench https://github.com/DexRetargetBench/h2r-bench.git 78a2a2d6748937b4bee966c7b93cb616b004a0ea
# The Unitree G1 model (Apache-2.0).
fetch mjlab https://github.com/mujocolab/mjlab.git ee7df0329cac999e9dec69415ee2346151fc9be9 src/mjlab/asset_zoo/robots/unitree_g1

for P in "$ROOT"/patches/lean-retarget-*.patch; do
  git -C "$DEPS/lean-retarget" apply --reverse --check "$P" 2>/dev/null || git -C "$DEPS/lean-retarget" apply "$P"
done
(cd "$DEPS/lean-retarget" && uv sync --locked --no-dev)
(cd "$DEPS/h2r-bench" && uv sync --locked --no-dev --extra mujoco)
echo "Done. Next: uv sync && uv run dexband setup"
