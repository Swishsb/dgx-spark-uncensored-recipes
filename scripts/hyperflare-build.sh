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

CARGO_VER="$((cargo --version 2>/dev/null || true) | awk '{print $2}')"
if [[ -z "$CARGO_VER" ]]; then
  echo "ERROR: Could not determine cargo version ('cargo --version' failed)." >&2
  exit 1
fi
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

NVCC_REL="$((nvcc --version 2>/dev/null || true) | sed -nE 's/.*release ([0-9]+)\.([0-9]+).*/\1.\2/p' | head -n1)"
if [[ -z "$NVCC_REL" ]]; then
  echo "ERROR: Could not determine CUDA toolkit version ('nvcc --version' failed or returned unexpected output)." >&2
  exit 1
fi
NVCC_MAJ="${NVCC_REL%%.*}"
NVCC_MIN="${NVCC_REL##*.}"
if (( NVCC_MAJ < 13 || (NVCC_MAJ == 13 && NVCC_MIN < 2) )); then
  echo "ERROR: CUDA toolkit nvcc ${NVCC_REL} detected, but NVIDIA HyperFlare requires CUDA 13.2+ (install cuda-toolkit-13-2)." >&2
  exit 1
fi

case "$FLARE_LTO" in
  thin|fat) ;;
  *)
    echo "ERROR: Invalid FLARE_LTO='$FLARE_LTO' (expected thin or fat)." >&2
    exit 1
    ;;
esac
case "$FLARE_SKIP_FLASHINFER_UPGRADE" in
  0|1) ;;
  *)
    echo "ERROR: Invalid FLARE_SKIP_FLASHINFER_UPGRADE='$FLARE_SKIP_FLASHINFER_UPGRADE' (expected 0 or 1)." >&2
    exit 1
    ;;
esac

_trim_ws() {
  local s="$1"
  s="${s#"${s%%[![:space:]]*}"}"
  s="${s%"${s##*[![:space:]]}"}"
  printf '%s' "$s"
}
_trim_pr_list() {
  local raw="$1" out="" tok=""
  local -a items=()
  IFS=', ' read -r -a items <<< "$raw"
  for tok in ${items[@]+"${items[@]}"}; do
    tok="$(_trim_ws "$tok")"
    [[ -n "$tok" ]] || continue
    out="${out:+${out} }${tok}"
  done
  printf '%s' "$out"
}
HYPERFLARE_PR_NUMBERS="$(_trim_pr_list "$HYPERFLARE_PR_NUMBERS")"
RECIPES_PR_NUMBERS="$(_trim_pr_list "$RECIPES_PR_NUMBERS")"
FLASHINFER_REF="$(_trim_ws "$FLASHINFER_REF")"
FLASHINFER_PR_NUMBERS="$(_trim_pr_list "$FLASHINFER_PR_NUMBERS")"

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

_merge_upstream_prs() {
  local repo_dir="$1" gh_repo="$2" env_name="$3" pr_numbers="$4"
  [[ -n "$pr_numbers" ]] || return 0
  echo "=== Merging optional upstream ${gh_repo} PR(s): ${pr_numbers} ==="
  (
    cd "$repo_dir"
    git checkout -B spark-local-prs HEAD

    # Combined patch-id of PR head vs its merge-base with current HEAD.
    _pr_combined_patch_id() {
      local pr_ref="$1" mb
      mb="$(git merge-base HEAD "$pr_ref")"
      git diff "$mb" "$pr_ref" | git patch-id --stable | awk '{print $1}'
    }

    _FIRST_PARENT_PATCH_IDS=""
    _first_parent_patch_ids() {
      if [[ -z "$_FIRST_PARENT_PATCH_IDS" ]]; then
        _FIRST_PARENT_PATCH_IDS="$(git log -p --first-parent --pretty=format:'COMMIT %H' | git patch-id --stable || true)"
      fi
      printf '%s\n' "$_FIRST_PARENT_PATCH_IDS"
    }

    # True when this PR's changes are already in the current tree.
    # Covers merge-commit landings (PR head is an ancestor) and squash landings
    # (PR head is not an ancestor, but the combined diff matches a landed commit).
    # Pass thorough=1 to scan first-parent patch-ids when cheaper checks miss.
    _pr_already_present() {
      local pr="$1"
      local thorough="${2:-0}"
      local pr_ref="refs/remotes/origin/pr-${pr}"
      local cherry="" commit="" want="" pid="" json="" merge_sha="" merged="" parsed=""

      if git merge-base --is-ancestor "$pr_ref" HEAD; then
        return 0
      fi

      cherry="$(git cherry HEAD "$pr_ref" 2>/dev/null || true)"
      if [[ -n "$cherry" ]] && ! grep -q '^+' <<< "$cherry"; then
        return 0
      fi

      if command -v curl >/dev/null 2>&1 && command -v python3 >/dev/null 2>&1; then
        json="$(curl -fsSL --max-time 10 -H 'Accept: application/vnd.github+json' \
          "https://api.github.com/repos/${gh_repo}/pulls/${pr}" 2>/dev/null || true)"
        if [[ -n "$json" ]]; then
          parsed="$(printf '%s' "$json" | python3 -c 'import json,sys
try:
    d=json.load(sys.stdin)
except Exception:
    raise SystemExit(0)
print("1" if d.get("merged") else "0")
print(d.get("merge_commit_sha") or "")
' 2>/dev/null || true)"
          merged="$(printf '%s\n' "$parsed" | sed -n '1p')"
          merge_sha="$(printf '%s\n' "$parsed" | sed -n '2p')"
          if [[ "$merged" == "1" && "$merge_sha" =~ ^[0-9a-f]{40}$ ]]; then
            if ! git cat-file -e "${merge_sha}^{commit}" 2>/dev/null; then
              git fetch origin "$merge_sha" >/dev/null 2>&1 || true
            fi
            if git cat-file -e "${merge_sha}^{commit}" 2>/dev/null \
                && git merge-base --is-ancestor "$merge_sha" HEAD; then
              return 0
            fi
            # Merged upstream, but this checkout does not contain the landing commit
            # (for example a pinned ref from before the merge). Keep going so the PR
            # can still be applied locally.
          elif [[ "$merged" == "0" && "$thorough" != "1" ]]; then
            return 1
          fi
        fi
      fi

      want="$(_pr_combined_patch_id "$pr_ref")"
      [[ -n "$want" ]] || return 1

      # Fast path: GitHub squash subjects include "(#N)".
      while read -r commit; do
        [[ -z "$commit" ]] && continue
        pid="$(git diff "${commit}^" "$commit" 2>/dev/null | git patch-id --stable | awk '{print $1}')"
        if [[ -n "$pid" && "$pid" == "$want" ]]; then
          return 0
        fi
      done < <(git log --first-parent --format='%H' --grep="(#${pr})" || true)

      if [[ "$thorough" == "1" ]]; then
        while read -r pid; do
          pid="${pid%% *}"
          if [[ -n "$pid" && "$pid" == "$want" ]]; then
            return 0
          fi
        done < <(_first_parent_patch_ids)
      fi

      return 1
    }

    IFS=', ' read -r -a _pr_list <<< "$pr_numbers"
    for _pr in ${_pr_list[@]+"${_pr_list[@]}"}; do
      [[ -z "$_pr" ]] && continue
      if [[ ! "$_pr" =~ ^[0-9]+$ ]]; then
        echo "ERROR: Invalid PR number '$_pr' in ${env_name} (expected positive integers)." >&2
        exit 1
      fi
      echo "  -> Fetching ${gh_repo} PR #${_pr}..."
      git fetch origin "+pull/${_pr}/head:refs/remotes/origin/pr-${_pr}"
      if _pr_already_present "$_pr" 0; then
        echo "  -> Skipping PR #${_pr}: already present in the current tree (no-op)."
        continue
      fi
      echo "  -> Merging PR #${_pr}..."
      if ! git -c user.name="Spark Local" -c user.email="local@localhost" \
          merge --no-edit --no-ff "refs/remotes/origin/pr-${_pr}"; then
        git merge --abort >/dev/null 2>&1 || true
        if _pr_already_present "$_pr" 1; then
          echo "  -> Skipping PR #${_pr}: already present in the current tree (no-op)."
          continue
        fi
        echo "ERROR: Failed to cleanly merge upstream ${gh_repo} PR #${_pr}." >&2
        echo "       (If PR #${_pr} conflicts with another listed PR, remove one of them from ${env_name}.)" >&2
        exit 1
      fi
    done
  )
}

echo "=== 1. Clone/update & build official NVIDIA/hyperflare-inference (${HYPERFLARE_REF}) ==="
if [[ ! -d "$FLARE_ROOT/hyperflare" ]]; then
  git clone https://github.com/NVIDIA/hyperflare-inference.git "$FLARE_ROOT/hyperflare"
fi
_checkout_ref "$FLARE_ROOT/hyperflare" "$HYPERFLARE_REF"
_merge_upstream_prs "$FLARE_ROOT/hyperflare" "NVIDIA/hyperflare-inference" "HYPERFLARE_PR_NUMBERS" "$HYPERFLARE_PR_NUMBERS"
CARGO_PROFILE_DIR="release"
CARGO_PROFILE_ARGS=(--release)
if { [[ -f "$FLARE_ROOT/hyperflare/flare-cli/Cargo.toml" ]] && grep -Eq '^\[profile\.dist\]' "$FLARE_ROOT/hyperflare/flare-cli/Cargo.toml"; } || \
   { [[ -f "$FLARE_ROOT/hyperflare/Cargo.toml" ]] && grep -Eq '^\[profile\.dist\]' "$FLARE_ROOT/hyperflare/Cargo.toml"; }; then
  CARGO_PROFILE_DIR="dist"
  CARGO_PROFILE_ARGS=(--profile dist)
fi
CARGO_ARTIFACTS_JSON="$FLARE_ROOT/.cargo-build-artifacts.jsonl"
trap 'rm -f "$CARGO_ARTIFACTS_JSON"' EXIT
(
  cd "$FLARE_ROOT/hyperflare/flare-cli"
  # Native C/C++ flags optimize selene/native/kv_codec/cpu.cpp (CPU ZKV1) and turbojpeg (vision decode) for ARMv9.2/X925.
  if [[ -n "$FLARE_CFLAGS" ]]; then export CFLAGS="$FLARE_CFLAGS"; else unset CFLAGS; fi
  if [[ -n "$FLARE_CXXFLAGS" ]]; then export CXXFLAGS="$FLARE_CXXFLAGS"; else unset CXXFLAGS; fi
  unset CARGO_PROFILE_DIST_LTO CARGO_PROFILE_RELEASE_LTO
  if [[ "$FLARE_LTO" == "fat" && "$CARGO_PROFILE_DIR" == "dist" ]]; then
    export CARGO_PROFILE_DIST_LTO="fat"
  elif [[ "$FLARE_LTO" == "fat" ]]; then
    export CARGO_PROFILE_RELEASE_LTO="fat"
  fi
  if [[ -n "$FLARE_RUSTFLAGS" ]]; then
    echo "  -> Building flare with ${CARGO_PROFILE_ARGS[*]} (LTO=${FLARE_LTO}, RUSTFLAGS='${FLARE_RUSTFLAGS}', CFLAGS='${FLARE_CFLAGS}', CXXFLAGS='${FLARE_CXXFLAGS}')"
    RUSTFLAGS="$FLARE_RUSTFLAGS" cargo build --locked "${CARGO_PROFILE_ARGS[@]}" --message-format=json-render-diagnostics > "$CARGO_ARTIFACTS_JSON"
  else
    unset RUSTFLAGS
    echo "  -> Building flare with ${CARGO_PROFILE_ARGS[*]} (LTO=${FLARE_LTO}, CFLAGS='${FLARE_CFLAGS}', CXXFLAGS='${FLARE_CXXFLAGS}')"
    cargo build --locked "${CARGO_PROFILE_ARGS[@]}" --message-format=json-render-diagnostics > "$CARGO_ARTIFACTS_JSON"
  fi
)
BUILT_FLARE_BIN="$(python3 - "$CARGO_ARTIFACTS_JSON" <<'PY'
import json, sys
exe = ""
with open(sys.argv[1], "r", encoding="utf-8", errors="replace") as f:
    for raw in f:
        raw = raw.strip()
        if not raw.startswith("{"):
            continue
        try:
            msg = json.loads(raw)
        except Exception:
            continue
        if msg.get("reason") != "compiler-artifact":
            continue
        tgt = msg.get("target") or {}
        if tgt.get("name") == "flare" and "bin" in (tgt.get("kind") or []):
            cand = msg.get("executable")
            if isinstance(cand, str) and cand:
                exe = cand
print(exe)
PY
)"
rm -f "$CARGO_ARTIFACTS_JSON"
if [[ -z "$BUILT_FLARE_BIN" ]]; then
  # Fallback if cargo did not emit compiler-artifact JSON (e.g. wrapper shim).
  # Relative CARGO_TARGET_DIR is resolved by Cargo relative to the build working directory ($FLARE_ROOT/hyperflare/flare-cli).
  if [[ -n "${CARGO_TARGET_DIR:-}" ]]; then
    _fallback_target="$(cd "$FLARE_ROOT/hyperflare/flare-cli" && _abs_path "$CARGO_TARGET_DIR")"
    BUILT_FLARE_BIN="${_fallback_target}/${CARGO_BUILD_TARGET:+${CARGO_BUILD_TARGET}/}${CARGO_PROFILE_DIR}/flare"
    unset _fallback_target
  else
    BUILT_FLARE_BIN="$FLARE_ROOT/hyperflare/flare-cli/target/${CARGO_BUILD_TARGET:+${CARGO_BUILD_TARGET}/}${CARGO_PROFILE_DIR}/flare"
  fi
fi
if [[ ! -x "$BUILT_FLARE_BIN" ]]; then
  echo "ERROR: Expected built flare binary was not found or not executable at: $BUILT_FLARE_BIN" >&2
  exit 1
fi
printf '%s\n' "$BUILT_FLARE_BIN" > "$FLARE_ROOT/flare-bin.path"

echo "=== 2. Clone/update & sync official local-inference-lab/hyperflare-recipes (${RECIPES_REF}) ==="
if [[ ! -d "$FLARE_ROOT/recipes" ]]; then
  git clone https://github.com/local-inference-lab/hyperflare-recipes.git "$FLARE_ROOT/recipes"
fi
_checkout_ref "$FLARE_ROOT/recipes" "$RECIPES_REF"
_merge_upstream_prs "$FLARE_ROOT/recipes" "local-inference-lab/hyperflare-recipes" "RECIPES_PR_NUMBERS" "$RECIPES_PR_NUMBERS"

USE_LOCAL_FLASHINFER=0
if [[ -n "$FLASHINFER_REF" || -n "$FLASHINFER_PR_NUMBERS" ]]; then
  USE_LOCAL_FLASHINFER=1
  FI_REF="${FLASHINFER_REF:-main}"
  echo "=== 2b. Clone/update local-inference-lab/flashinfer (${FI_REF}) ==="
  if [[ ! -d "$FLARE_ROOT/flashinfer" ]]; then
    git clone https://github.com/local-inference-lab/flashinfer.git "$FLARE_ROOT/flashinfer"
  fi
  _checkout_ref "$FLARE_ROOT/flashinfer" "$FI_REF"
  _merge_upstream_prs "$FLARE_ROOT/flashinfer" "local-inference-lab/flashinfer" "FLASHINFER_PR_NUMBERS" "$FLASHINFER_PR_NUMBERS"
fi

USE_LOCAL_FLARE=0
if [[ "$HYPERFLARE_REF" != "main" || -n "$HYPERFLARE_PR_NUMBERS" ]]; then
  USE_LOCAL_FLARE=1
fi

(
  cd "$FLARE_ROOT/recipes"
  # Match upstream scripts/dev_env.py build env so flashinfer-python builds cleanly without pip isolation issues.
  export BUILD_NVEP=0
  export FLASHINFER_BUILD_NO_PIP=1
  if [[ -n "$FLARE_RUSTFLAGS" ]]; then export RUSTFLAGS="$FLARE_RUSTFLAGS"; else unset RUSTFLAGS; fi
  if [[ -n "$FLARE_CFLAGS" ]]; then export CFLAGS="$FLARE_CFLAGS"; else unset CFLAGS; fi
  if [[ -n "$FLARE_CXXFLAGS" ]]; then export CXXFLAGS="$FLARE_CXXFLAGS"; else unset CXXFLAGS; fi

  # Use .venv/bin/python when present, else host python3 so fresh builds on RECIPES_REF=main
  # apply the exact same dev_env.py upgrade policy in a single uv sync pass (fixing stale flashinfer-python).
  DEVENV_PY=""
  if [[ -x .venv/bin/python ]]; then
    DEVENV_PY=".venv/bin/python"
  elif command -v python3 >/dev/null 2>&1; then
    DEVENV_PY="python3"
  fi

  if [[ -n "$DEVENV_PY" && -f scripts/dev_env.py && "$RECIPES_REF" == "main" ]]; then
    if (( USE_LOCAL_FLARE == 0 && USE_LOCAL_FLASHINFER == 0 )); then
      if (( FLARE_SKIP_FLASHINFER_UPGRADE == 1 )); then
        "$DEVENV_PY" scripts/dev_env.py upgrade --flare
      else
        "$DEVENV_PY" scripts/dev_env.py upgrade
      fi
    elif (( USE_LOCAL_FLARE == 1 && USE_LOCAL_FLASHINFER == 0 )); then
      if (( FLARE_SKIP_FLASHINFER_UPGRADE == 1 )); then
        uv sync --extra test
      else
        "$DEVENV_PY" scripts/dev_env.py upgrade --flashinfer
      fi
    elif (( USE_LOCAL_FLARE == 0 && USE_LOCAL_FLASHINFER == 1 )); then
      "$DEVENV_PY" scripts/dev_env.py upgrade --flare
    else
      uv sync --extra test
    fi
  else
    uv sync --extra test
  fi

  if (( USE_LOCAL_FLARE == 1 || USE_LOCAL_FLASHINFER == 1 )); then
    if [[ ! -x .venv/bin/python || ! -f scripts/dev_env.py ]]; then
      echo "ERROR: Cannot link local hyperflare/flashinfer checkout: .venv/bin/python or scripts/dev_env.py is missing." >&2
      exit 1
    fi
    LINK_ARGS=(link --no-sync)
    if (( USE_LOCAL_FLARE == 1 )); then
      LINK_ARGS+=(--flare "$FLARE_ROOT/hyperflare")
    fi
    if (( USE_LOCAL_FLASHINFER == 1 )); then
      LINK_ARGS+=(--flashinfer "$FLARE_ROOT/flashinfer")
    fi
    .venv/bin/python scripts/dev_env.py "${LINK_ARGS[@]}"
  fi
)

echo "[OK] Official upstream NVIDIA HyperFlare stack built under $FLARE_ROOT."
echo "  flare binary: $BUILT_FLARE_BIN (recorded in $FLARE_ROOT/flare-bin.path)"
echo "  ignition CLI: $FLARE_ROOT/recipes/.venv/bin/ignition"
echo "Host check:  $BUILT_FLARE_BIN doctor  (verifies Linux THP / mapped-host bandwidth, #1433)"
echo "Next step:   MODEL=nano ./scripts/hyperflare-export.sh  (and/or MODEL=glimmer ./scripts/hyperflare-export.sh)"
echo "After updating recipes, re-export / re-prepare both cores to pick up merged kernels (#746/flashinfer#786, flashinfer#847, #630, #810, #788, #832)."
