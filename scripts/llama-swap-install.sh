#!/usr/bin/env bash
# Install official mostlygeek/llama-swap binary (SHA-256 verified) into ~/.local/bin/llama-swap.
# Idempotent: skips download if already installed (pass FORCE=1 to upgrade/reinstall).
set -euo pipefail

# shellcheck source=common.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

INSTALL_DIR="${LLAMA_SWAP_INSTALL_DIR:-$HOME/.local/bin}"
TARGET_BIN="${LLAMA_SWAP_BIN:-$INSTALL_DIR/llama-swap}"

if [[ "${FORCE:-0}" != "1" && -x "$TARGET_BIN" ]]; then
  CURRENT_VER="$("$TARGET_BIN" -version 2>&1 || true)"
  if [[ -z "$LLAMA_SWAP_VERSION" || "$CURRENT_VER" == *"${LLAMA_SWAP_VERSION#v}"* ]]; then
    echo "[OK] llama-swap already installed at $TARGET_BIN ($CURRENT_VER)"
    echo "     (Pass FORCE=1 or LLAMA_SWAP_VERSION=vXXX to reinstall/upgrade.)"
    exit 0
  fi
fi

OS="$(uname -s)"
if [[ "$OS" != "Linux" ]]; then
  echo "ERROR: llama-swap-install.sh targets Linux (detected OS: $OS)." >&2
  exit 1
fi

ARCH="$(uname -m)"
case "$ARCH" in
  aarch64|arm64) LS_ARCH="arm64" ;;
  x86_64|amd64)  LS_ARCH="amd64" ;;
  *)
    echo "ERROR: Unsupported architecture '$ARCH' (expected aarch64/arm64 or x86_64)." >&2
    exit 1
    ;;
esac

for tool in curl tar python3; do
  if ! command -v "$tool" >/dev/null 2>&1; then
    echo "ERROR: Required tool '$tool' not found in PATH." >&2
    exit 1
  fi
done

if [[ -n "$LLAMA_SWAP_VERSION" ]]; then
  TAG="v${LLAMA_SWAP_VERSION#v}"
else
  echo "Checking latest official mostlygeek/llama-swap release..."
  TAG="$(curl -fsSL https://api.github.com/repos/mostlygeek/llama-swap/releases/latest \
    | python3 -c 'import json, sys; print(json.load(sys.stdin)["tag_name"])')"
fi

if [[ ! "$TAG" =~ ^v[0-9]+(\.[0-9]+)*$ ]]; then
  echo "ERROR: Unexpected release tag '$TAG'." >&2
  exit 1
fi

VER_NUM="${TAG#v}"
TARBALL="llama-swap_${VER_NUM}_linux_${LS_ARCH}.tar.gz"
CHECKSUMS="llama-swap_${VER_NUM}_checksums.txt"
BASE_URL="https://github.com/mostlygeek/llama-swap/releases/download/${TAG}"

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

echo "Downloading llama-swap ${TAG} (${TARBALL}) and checksums..."
curl -fsSL -o "$TMP_DIR/$TARBALL" "${BASE_URL}/${TARBALL}"
curl -fsSL -o "$TMP_DIR/$CHECKSUMS" "${BASE_URL}/${CHECKSUMS}"

echo "Verifying SHA-256 checksum..."
(
  cd "$TMP_DIR"
  EXPECTED_LINE="$(awk -v f="$TARBALL" '$2 == f || $2 == ("*" f) { print $0; exit }' "$CHECKSUMS")"
  if [[ -z "$EXPECTED_LINE" ]]; then
    echo "ERROR: Could not find ${TARBALL} entry in ${CHECKSUMS}." >&2
    exit 1
  fi
  printf '%s\n' "$EXPECTED_LINE" > expected.sha256
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum -c expected.sha256
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 -c expected.sha256
  else
    python3 -c '
import hashlib, sys
expected, fname = open(sys.argv[1]).read().split()[:2]
actual = hashlib.sha256(open(fname, "rb").read()).hexdigest()
if actual != expected:
    raise SystemExit(f"SHA-256 mismatch: expected {expected}, got {actual}")
print(f"{fname}: OK")
' expected.sha256
  fi
)

tar -xzf "$TMP_DIR/$TARBALL" -C "$TMP_DIR"
EXTRACTED_BIN="$(find "$TMP_DIR" -maxdepth 2 -type f -name 'llama-swap' | head -n 1 || true)"
if [[ -z "$EXTRACTED_BIN" || ! -f "$EXTRACTED_BIN" ]]; then
  echo "ERROR: llama-swap binary not found inside ${TARBALL}." >&2
  exit 1
fi

mkdir -p "$(dirname "$TARGET_BIN")"
install -m 0755 "$EXTRACTED_BIN" "$TARGET_BIN"

echo "[OK] Installed llama-swap at $TARGET_BIN:"
"$TARGET_BIN" -version
echo "Next step: ./scripts/llama-swap-start.sh"
