#!/usr/bin/env bash
# Build official upstream NVIDIA HyperFlare (main) + local-inference-lab/hyperflare-recipes (main).
set -euo pipefail

# shellcheck source=common.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

MISSING_TOOLS=()
for cmd in git cargo uv nvcc protoc cmake ninja pkg-config; do
  command -v "$cmd" >/dev/null 2>&1 || MISSING_TOOLS+=("$cmd")
done
if (( ${#MISSING_TOOLS[@]} > 0 )); then
  echo "ERROR: Missing required build tool(s): ${MISSING_TOOLS[*]}" >&2
  echo "  Quick install on Ubuntu/DGX OS: ./scripts/install-deps.sh" >&2
  echo "  Or manually: sudo apt-get update && sudo apt-get install -y build-essential protobuf-compiler cmake ninja-build pkg-config libssl-dev python3-dev liburing-dev" >&2
  echo "  Install uv:   curl -LsSf https://astral.sh/uv/install.sh | sh" >&2
  echo "  Install Rust: curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh" >&2
  exit 1
fi

CARGO_VER="$(cargo --version 2>/dev/null | awk '{print $2}')"
CARGO_MAJOR="${CARGO_VER%%.*}"
CARGO_MINOR="${CARGO_VER#*.}"; CARGO_MINOR="${CARGO_MINOR%%.*}"
if [[ "$CARGO_MAJOR" =~ ^[0-9]+$ && "$CARGO_MINOR" =~ ^[0-9]+$ ]] && (( CARGO_MAJOR < 1 || (CARGO_MAJOR == 1 && CARGO_MINOR < 88) )); then
  echo "ERROR: cargo >= 1.88 is required by NVIDIA/hyperflare-inference (found ${CARGO_VER})." >&2
  echo "Run ./scripts/install-deps.sh or 'rustup update stable'." >&2
  exit 1
fi

if ! pkg-config --exists openssl liburing 2>/dev/null; then
  echo "WARN: pkg-config did not find openssl and/or liburing dev headers." >&2
  echo "      If the build fails, run: sudo apt-get install -y libssl-dev python3-dev liburing-dev" >&2
fi

NVCC_REL="$(nvcc --version 2>/dev/null | sed -nE 's/.*release ([0-9]+)\.([0-9]+).*/\1.\2/p' | head -n1)"
if [[ -n "$NVCC_REL" ]]; then
  NVCC_MAJ="${NVCC_REL%%.*}"
  NVCC_MIN="${NVCC_REL##*.}"
  if (( NVCC_MAJ < 13 || (NVCC_MAJ == 13 && NVCC_MIN < 2) )); then
    echo "ERROR: CUDA toolkit nvcc ${NVCC_REL} detected, but NVIDIA HyperFlare requires CUDA 13.2+ (install cuda-toolkit-13-2)." >&2
    exit 1
  fi
fi

mkdir -p "$FLARE_ROOT"
cd "$FLARE_ROOT"

_checkout_ref() {
  local dir="$1" ref="$2"
  (
    cd "$dir"
    git fetch --tags origin
    if git show-ref --verify --quiet "refs/remotes/origin/${ref}"; then
      git checkout -B "$ref" "origin/${ref}"
    else
      git checkout --detach "$ref"
    fi
  )
}

echo "=== 1. Clone/update & build official NVIDIA/hyperflare-inference (${HYPERFLARE_REF}) ==="
if [[ ! -d "$FLARE_ROOT/hyperflare" ]]; then
  git clone https://github.com/NVIDIA/hyperflare-inference.git "$FLARE_ROOT/hyperflare"
fi
_checkout_ref "$FLARE_ROOT/hyperflare" "$HYPERFLARE_REF"
(
  cd "$FLARE_ROOT/hyperflare/flare-cli"
  cargo build --release --locked
)

echo "=== 2. Clone/update & sync official local-inference-lab/hyperflare-recipes (${RECIPES_REF}) ==="
if [[ ! -d "$FLARE_ROOT/recipes" ]]; then
  git clone https://github.com/local-inference-lab/hyperflare-recipes.git "$FLARE_ROOT/recipes"
fi
_checkout_ref "$FLARE_ROOT/recipes" "$RECIPES_REF"

if [[ -n "$RECIPES_PR_NUMBERS" ]]; then
  echo "=== Merging optional upstream hyperflare-recipes PR(s): ${RECIPES_PR_NUMBERS} ==="
  (
    cd "$FLARE_ROOT/recipes"
    git checkout -B spark-local-prs HEAD
    IFS=', ' read -r -a _pr_list <<< "$RECIPES_PR_NUMBERS"
    for _pr in ${_pr_list[@]+"${_pr_list[@]}"}; do
      [[ -z "$_pr" ]] && continue
      if [[ ! "$_pr" =~ ^[0-9]+$ ]]; then
        echo "ERROR: Invalid PR number '$_pr' in RECIPES_PR_NUMBERS (expected positive integers)." >&2
        exit 1
      fi
      echo "  -> Fetching & merging PR #${_pr}..."
      git fetch origin "pull/${_pr}/head:refs/remotes/origin/pr-${_pr}"
      if ! git -c user.name="Spark Local" -c user.email="local@localhost" \
          merge --no-edit --no-ff "refs/remotes/origin/pr-${_pr}"; then
        git merge --abort >/dev/null 2>&1 || true
        echo "ERROR: Failed to cleanly merge upstream hyperflare-recipes PR #${_pr}." >&2
        echo "       (If PR #${_pr} was already merged upstream or conflicts with another PR, remove it from RECIPES_PR_NUMBERS.)" >&2
        exit 1
      fi
    done
  )
fi

(
  cd "$FLARE_ROOT/recipes"
  # Match upstream scripts/dev_env.py build env so flashinfer-python builds cleanly without pip isolation issues.
  export BUILD_NVEP=0
  export FLASHINFER_BUILD_NO_PIP=1
  if [[ "$HYPERFLARE_REF" == "main" && "$RECIPES_REF" == "main" && -z "$RECIPES_PR_NUMBERS" ]]; then
    if [[ -x .venv/bin/python && -f scripts/dev_env.py ]]; then
      .venv/bin/python scripts/dev_env.py upgrade
    else
      uv sync --extra test
    fi
  else
    # Honor pinned RECIPES_REF lockfile (or local PR merges); when HYPERFLARE_REF is pinned,
    # also link ignition + flare-heliopause from the pinned local hyperflare checkout.
    uv sync --extra test
    if [[ "$HYPERFLARE_REF" != "main" && -x .venv/bin/python && -f scripts/dev_env.py ]]; then
      .venv/bin/python scripts/dev_env.py link --no-sync --flare "$FLARE_ROOT/hyperflare"
    fi
  fi
)

echo "[OK] Official upstream NVIDIA HyperFlare stack built under $FLARE_ROOT."
echo "  flare binary: $FLARE_ROOT/hyperflare/flare-cli/target/release/flare"
echo "  ignition CLI: $FLARE_ROOT/recipes/.venv/bin/ignition"
echo "Next step: MODEL=nano ./scripts/hyperflare-export.sh  (and/or MODEL=glimmer ./scripts/hyperflare-export.sh)"
