#!/usr/bin/env bash
set -euo pipefail

# shellcheck source=common.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

FAIL=0
WARN=0

ok()   { printf "[OK]   %s\n" "$*"; }
warn() { printf "[WARN] %s\n" "$*"; WARN=$((WARN + 1)); }
fail() { printf "[FAIL] %s\n" "$*"; FAIL=$((FAIL + 1)); }

echo "=== DGX Spark Preflight Check ==="

ARCH="$(uname -m)"
if [[ "$ARCH" == "aarch64" || "$ARCH" == "arm64" ]]; then
  ok "Architecture: $ARCH"
else
  warn "Architecture is $ARCH (DGX Spark is aarch64; x86_64 works too if you have >=80 GB VRAM)"
fi

if [[ -r /proc/meminfo ]]; then
  MEM_TOTAL_KB="$(awk '/^MemTotal:/ {print $2}' /proc/meminfo)"
  MEM_AVAIL_KB="$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)"
  MEM_TOTAL_GIB=$(( MEM_TOTAL_KB / 1024 / 1024 ))
  MEM_AVAIL_GIB=$(( MEM_AVAIL_KB / 1024 / 1024 ))
  if (( MEM_TOTAL_GIB >= 100 )); then
    ok "System memory: ${MEM_TOTAL_GIB} GiB total (${MEM_AVAIL_GIB} GiB available)"
  else
    fail "Only ${MEM_TOTAL_GIB} GiB total memory detected (128 GB DGX Spark required; model needs ~60 GiB + KV cache)"
  fi
  if (( MEM_AVAIL_GIB < 75 )); then
    warn "Only ${MEM_AVAIL_GIB} GiB currently available — stop other GPU/LLM processes before starting a server"
  fi
else
  warn "Could not read /proc/meminfo (not running on Linux?)"
fi

GPU_NAME=""
DRIVER_VER=""
DRIVER_MAJOR=""
if command -v nvidia-smi >/dev/null 2>&1; then
  NSMI_RC=0
  NSMI_RAW="$(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>&1)" || NSMI_RC=$?
  NSMI_FIRST="$(printf '%s\n' "$NSMI_RAW" | sed -n '1{s/^[[:space:]]*//;s/[[:space:]]*$//;p;q}')"
  if (( NSMI_RC != 0 )) || [[ -z "$NSMI_FIRST" || "$NSMI_FIRST" != *,* ]]; then
    fail "nvidia-smi query failed (exit ${NSMI_RC}): ${NSMI_FIRST:-no output}"
  else
    GPU_NAME="$(printf '%s' "$NSMI_FIRST" | awk -F',' '{gsub(/^[[:space:]]+|[[:space:]]+$/, "", $1); print $1}')"
    DRIVER_VER="$(printf '%s' "$NSMI_FIRST" | awk -F',' '{gsub(/^[[:space:]]+|[[:space:]]+$/, "", $2); print $2}')"
    DRIVER_MAJOR="${DRIVER_VER%%.*}"
    if [[ -z "$GPU_NAME" || ! "$DRIVER_VER" =~ ^[0-9]+(\.[0-9]+)+$ ]]; then
      fail "nvidia-smi returned unparseable GPU/driver info: '${NSMI_FIRST}'"
    else
      ok "GPU: ${GPU_NAME} | NVIDIA Driver: ${DRIVER_VER}"
      if _is_uint "$DRIVER_MAJOR" && (( ${#DRIVER_MAJOR} <= 4 && DRIVER_MAJOR < 595 )); then
        warn "Driver ${DRIVER_VER} (< 595; R580 fails) may hit cudaErrorUnsupportedPtxVersion on vllm:nightly cu132 wheels. Update DGX OS / driver to R595+ (verified 620.x)."
      fi
    fi
  fi
else
  fail "nvidia-smi not found"
fi

for tool in curl python3; do
  if command -v "$tool" >/dev/null 2>&1; then
    ok "Core tool present: $tool"
  else
    fail "Required core tool '$tool' not found in PATH"
  fi
done

# Docker is only required for vLLM Nightly (not NVIDIA HyperFlare).
if command -v docker >/dev/null 2>&1; then
  if docker info >/dev/null 2>&1; then
    HAS_CDI=0
    if command -v nvidia-ctk >/dev/null 2>&1 && nvidia-ctk cdi list 2>/dev/null | grep -q "nvidia.com/gpu=all"; then
      HAS_CDI=1
    elif [[ -f /etc/cdi/nvidia.yaml || -f /var/run/cdi/nvidia.yaml ]]; then
      HAS_CDI=1
    fi
    if (( HAS_CDI == 1 )); then
      ok "Docker daemon reachable with NVIDIA CDI (nvidia.com/gpu=all; ready for vLLM Nightly)"
    elif docker info --format '{{json .Runtimes}}' 2>/dev/null | grep -qi "nvidia"; then
      ok "Docker daemon reachable with NVIDIA runtime (ready for vLLM Nightly)"
    else
      warn "Docker daemon reachable, but neither NVIDIA CDI nor NVIDIA Container Toolkit runtime was detected (needed for vLLM)"
    fi
  else
    if [[ "${REQUIRE_DOCKER:-0}" == "1" ]]; then
      fail "Docker is installed but daemon is not reachable (check permissions / docker group)"
    else
      warn "Docker daemon is not reachable (only needed for vLLM Nightly; NVIDIA HyperFlare does not need Docker)"
    fi
  fi
else
  if [[ "${REQUIRE_DOCKER:-0}" == "1" ]]; then
    fail "docker not found (required when REQUIRE_DOCKER=1)"
  else
    warn "docker not found (only needed for vLLM Nightly; NVIDIA HyperFlare does not need Docker)"
  fi
fi

_check_disk() {
  local label="$1" dir="$2" need_gb="$3"
  local check_path="$dir"
  while [[ ! -d "$check_path" ]]; do
    check_path="$(dirname "$check_path")"
  done
  local free_gb
  free_gb="$(df -BG "$check_path" 2>/dev/null | awk 'NR==2 {gsub(/G/,"",$4); print $4}' || true)"
  if [[ -n "$free_gb" && "$free_gb" =~ ^[0-9]+$ ]]; then
    if (( free_gb >= need_gb )); then
      ok "Disk space for ${label} at ${check_path}: ${free_gb} GB free (>= ${need_gb} GB needed)"
    else
      warn "Only ${free_gb} GB free for ${label} at ${check_path} (${need_gb} GB recommended; verify if weights are already downloaded)"
    fi
  fi
}

_mount_target() {
  local p="$1"
  while [[ ! -d "$p" ]]; do p="$(dirname "$p")"; done
  df -P "$p" 2>/dev/null | awk 'NR==2 {print $1}'
}

if [[ "$MODEL" == "all" ]]; then
  if [[ "$(_mount_target "$NANO_MODEL_DIR")" == "$(_mount_target "$GLIMMER_MODEL_DIR")" ]]; then
    _check_disk "MODEL=all (nano + glimmer)" "$NANO_MODEL_DIR" 100
  else
    _check_disk "MODEL=nano" "$NANO_MODEL_DIR" 75
    _check_disk "MODEL=glimmer" "$GLIMMER_MODEL_DIR" 25
  fi
elif [[ "$MODEL" == "glimmer" ]]; then
  _check_disk "MODEL=glimmer" "$GLIMMER_MODEL_DIR" 25
else
  _check_disk "MODEL=nano" "$NANO_MODEL_DIR" 75
fi

if command -v hf >/dev/null 2>&1; then
  ok "Hugging Face CLI found: $(command -v hf)"
elif command -v huggingface-cli >/dev/null 2>&1; then
  ok "Hugging Face CLI found: $(command -v huggingface-cli)"
else
  warn "Neither 'hf' nor 'huggingface-cli' found. Install before download: uv tool install huggingface-hub (or pip install -U huggingface_hub)"
fi

MISSING_FLARE=()
for tool in git cargo uv nvcc protoc cmake ninja pkg-config systemd-run; do
  command -v "$tool" >/dev/null 2>&1 || MISSING_FLARE+=("$tool")
done
if (( ${#MISSING_FLARE[@]} == 0 )); then
  ok "NVIDIA HyperFlare build tools present (git, cargo, uv, nvcc, protoc, cmake, ninja, pkg-config, systemd-run)"
  CARGO_VER="$((cargo --version 2>/dev/null || true) | awk '{print $2}')"
  CARGO_MAJOR="${CARGO_VER%%.*}"
  CARGO_MINOR="${CARGO_VER#*.}"; CARGO_MINOR="${CARGO_MINOR%%.*}"
  if [[ -z "$CARGO_VER" ]]; then
    warn "Could not determine cargo version ('cargo --version' failed)"
  elif [[ "$CARGO_MAJOR" =~ ^[0-9]+$ && "$CARGO_MINOR" =~ ^[0-9]+$ ]] && (( CARGO_MAJOR < 1 || (CARGO_MAJOR == 1 && CARGO_MINOR < 88) )); then
    warn "cargo ${CARGO_VER} is older than 1.88 (required by NVIDIA/hyperflare-inference edition 2024). Run ./scripts/install-deps.sh or 'rustup update stable'."
  fi
  NVCC_REL="$((nvcc --version 2>/dev/null || true) | sed -nE 's/.*release ([0-9]+)\.([0-9]+).*/\1.\2/p' | head -n1)"
  if [[ -n "$NVCC_REL" ]]; then
    NVCC_MAJ="${NVCC_REL%%.*}"
    NVCC_MIN="${NVCC_REL##*.}"
    if (( NVCC_MAJ < 13 || (NVCC_MAJ == 13 && NVCC_MIN < 2) )); then
      warn "CUDA toolkit nvcc is ${NVCC_REL} (< 13.2); NVIDIA HyperFlare requires CUDA 13.2+ (install cuda-toolkit-13-2)"
    else
      ok "CUDA toolkit (nvcc): ${NVCC_REL} (>= 13.2)"
    fi
  else
    warn "Could not determine CUDA toolkit nvcc version ('nvcc --version' failed)"
  fi
  if ! pkg-config --exists openssl liburing 2>/dev/null; then
    warn "Missing libssl-dev and/or liburing-dev headers for HyperFlare (run ./scripts/install-deps.sh or: sudo apt-get install -y libssl-dev liburing-dev python3-dev)"
  fi
  if command -v python3 >/dev/null 2>&1; then
    if ! python3 -c 'import pathlib, sysconfig, sys; sys.exit(0 if (pathlib.Path(sysconfig.get_paths()["include"]) / "Python.h").is_file() else 1)' 2>/dev/null; then
      warn "System python3-dev (Python.h) not found; run ./scripts/install-deps.sh or 'sudo apt-get install -y python3-dev' if uv uses system Python to build flare-heliopause"
    fi
  fi
else
  warn "Missing HyperFlare build tool(s): ${MISSING_FLARE[*]} (only needed for NVIDIA HyperFlare; install automatically with ./scripts/install-deps.sh)"
fi

if command -v systemctl >/dev/null 2>&1; then
  if systemctl --user show-environment >/dev/null 2>&1; then
    ok "systemd --user session reachable (for HyperFlare service)"
    if command -v loginctl >/dev/null 2>&1; then
      LINGER="$(loginctl show-user "${USER:-$(id -un)}" -p Linger --value 2>/dev/null || true)"
      if [[ "$LINGER" == "no" ]]; then
        warn "systemd user lingering is disabled (Linger=no); background HyperFlare server may stop on SSH logout. Enable with: sudo loginctl enable-linger ${USER:-$(id -un)}"
      fi
    fi
  else
    warn "systemd --user session is not reachable (check XDG_RUNTIME_DIR / DBus over SSH; required for HyperFlare scripts)"
  fi
fi

# Check Linux Transparent Hugepages (THP / 2 MiB mTHP) matching NVIDIA/hyperflare-inference#1433 (`flare doctor` host.thp).
THP_DIR="${THP_SYSFS_DIR:-/sys/kernel/mm/transparent_hugepage}"
if [[ -r "${THP_DIR}/enabled" && -r "${THP_DIR}/defrag" ]]; then
  THP_ENABLED="$(sed -nE 's/.*\[([^]]+)\].*/\1/p' "${THP_DIR}/enabled" | head -n1)"
  THP_DEFRAG="$(sed -nE 's/.*\[([^]]+)\].*/\1/p' "${THP_DIR}/defrag" | head -n1)"
  THP_PMD_BYTES=""
  THP_PMD_VALID=0
  if [[ -r "${THP_DIR}/hpage_pmd_size" ]]; then
    THP_PMD_BYTES="$(tr -d '[:space:]' < "${THP_DIR}/hpage_pmd_size" 2>/dev/null || true)"
    if _is_uint "$THP_PMD_BYTES" && (( THP_PMD_BYTES > 0 )); then
      THP_PMD_VALID=1
    fi
  fi
  THP_LARGE_PMD=0
  if (( THP_PMD_VALID == 1 )) && (( THP_PMD_BYTES > 2097152 )); then
    THP_LARGE_PMD=1
  fi
  THP_2M=""
  if (( THP_LARGE_PMD == 1 )) && [[ -r "${THP_DIR}/hugepages-2048kB/enabled" ]]; then
    THP_2M="$(sed -nE 's/.*\[([^]]+)\].*/\1/p' "${THP_DIR}/hugepages-2048kB/enabled" | head -n1)"
  fi
  THP_REM="enabled=madvise, defrag=never"
  if (( THP_LARGE_PMD == 1 )); then
    THP_REM="enabled=madvise, defrag=never, hugepages-2048kB/enabled=inherit"
  fi

  if [[ "$THP_ENABLED" != "always" && "$THP_ENABLED" != "madvise" && "$THP_ENABLED" != "never" ]] || \
     [[ "$THP_DEFRAG" != "always" && "$THP_DEFRAG" != "defer" && "$THP_DEFRAG" != "defer+madvise" && "$THP_DEFRAG" != "madvise" && "$THP_DEFRAG" != "never" ]]; then
    warn "Transparent hugepages could not be parsed cleanly (enabled=${THP_ENABLED:-unknown}, defrag=${THP_DEFRAG:-unknown}). Run 'flare doctor' to verify (${THP_REM})."
  elif (( THP_PMD_VALID == 0 )); then
    warn "Transparent hugepage PMD size (${THP_DIR}/hpage_pmd_size) is missing or invalid ('${THP_PMD_BYTES:-missing}'). Run 'flare doctor' to verify THP/2 MiB mTHP settings."
  elif [[ "$THP_ENABLED" == "never" ]]; then
    warn "Transparent hugepages disabled (enabled=never, defrag=${THP_DEFRAG}); base-page fallback can cut mapped-host memory bandwidth. Run 'flare doctor' for /etc/tmpfiles.d/flare-thp.conf remediation (${THP_REM})."
  elif (( THP_LARGE_PMD == 1 )); then
    # Large PMD (e.g. 512 MiB on ARM64 64 KiB-page DGX Spark kernels): defrag must be never (or madvise with enabled=always), and 2 MiB mTHP must be active.
    if [[ "$THP_DEFRAG" == "always" || "$THP_DEFRAG" == "defer" || "$THP_DEFRAG" == "defer+madvise" ]] || \
       { [[ "$THP_ENABLED" == "madvise" ]] && [[ "$THP_DEFRAG" == "madvise" ]]; }; then
      warn "Transparent hugepages enabled=${THP_ENABLED}, defrag=${THP_DEFRAG} on large-PMD kernel (${THP_PMD_BYTES} B) can stall compaction / block non-blocking MappedHost pre-faulting. Run 'flare doctor' (${THP_REM})."
    elif [[ -n "$THP_2M" ]] && {
      { [[ "$THP_DEFRAG" == "never" ]] && [[ "$THP_2M" != "always" && "$THP_2M" != "inherit" && "$THP_2M" != "madvise" ]]; } ||
      { [[ "$THP_ENABLED" == "always" && "$THP_DEFRAG" == "madvise" ]] && [[ "$THP_2M" != "always" && "$THP_2M" != "inherit" ]]; }
    }; then
      warn "Transparent hugepages 2 MiB mTHP is '${THP_2M}' on large-PMD kernel (enabled=${THP_ENABLED}, defrag=${THP_DEFRAG}); fragmented regions fall back to base pages. Run 'flare doctor' (${THP_REM})."
    else
      ok "Transparent hugepages: enabled=${THP_ENABLED}, defrag=${THP_DEFRAG}${THP_2M:+, 2M=${THP_2M}}"
    fi
  elif [[ "$THP_DEFRAG" == "always" ]] || { [[ "$THP_ENABLED" == "madvise" ]] && [[ "$THP_DEFRAG" == "madvise" || "$THP_DEFRAG" == "defer+madvise" ]]; }; then
    warn "Transparent hugepages enabled=${THP_ENABLED}, defrag=${THP_DEFRAG} can block parallel non-blocking MappedHost pre-faulting. Run 'flare doctor' for remediation (${THP_REM})."
  else
    ok "Transparent hugepages: enabled=${THP_ENABLED}, defrag=${THP_DEFRAG}"
  fi
fi

FLARE_BIN_CHECK="$(_resolve_flare_bin)"
if [[ -x "$FLARE_BIN_CHECK" ]]; then
  ok "HyperFlare binary built: ${FLARE_BIN_CHECK} (run '${FLARE_BIN_CHECK} doctor' for full THP/host preflight)"
fi

# DGX Spark GB10 OS / Hardware lossless performance checks (preventing silent 25-60% slowdowns).
# Require aarch64/arm64 AND a bounded GB10 GPU token (never matches GB100/GB102) or Cortex-X925/A725 topology when nvidia-smi is absent.
DETECTED_PCORES="$(_detect_spark_pcores)"
IS_GB10=0
if [[ "$ARCH" == "aarch64" || "$ARCH" == "arm64" ]]; then
  if [[ "${GPU_NAME:-}" =~ (^|[^A-Za-z0-9])GB10([^A-Za-z0-9]|$) ]] || { [[ -z "${GPU_NAME:-}" ]] && [[ -n "$DETECTED_PCORES" ]]; }; then
    IS_GB10=1
  fi
fi

if (( IS_GB10 == 1 )); then
  echo "=== DGX Spark GB10 Hardware/OS Health Checks ==="

  # 1. Cortex-X925 P-core detection (ARM implementer 0x41, part 0xd85 vs A725 E-core 0xd87) + SPARK_CPU_AFFINITY validation.
  RESOLVED_AFFINITY=""
  if ! RESOLVED_AFFINITY="$(_resolve_cpu_affinity 2>&1)"; then
    fail "Invalid SPARK_CPU_AFFINITY='${SPARK_CPU_AFFINITY}': ${RESOLVED_AFFINITY#ERROR: }"
  elif [[ -n "$DETECTED_PCORES" ]]; then
    case "$SPARK_CPU_AFFINITY" in
      ""|off|none)
        ok "Cortex-X925 P-cores detected: CPUs ${DETECTED_PCORES} (SPARK_CPU_AFFINITY=${SPARK_CPU_AFFINITY:-off}; pinning disabled)"
        ;;
      *)
        ok "Cortex-X925 P-cores detected: CPUs ${DETECTED_PCORES} (SPARK_CPU_AFFINITY=${SPARK_CPU_AFFINITY} -> CPUs ${RESOLVED_AFFINITY}; avoids A725 E-core migration)"
        ;;
    esac
  else
    warn "Could not distinguish Cortex-X925 P-cores from /proc/cpuinfo (set SPARK_CPU_AFFINITY=5-9,15-19 manually on GB10, or SPARK_CPU_AFFINITY=off)"
  fi

  # 2. GB10 EC clock-latch protection (#391208: UEFI/ACPI RTC writes via EC mailbox can latch GPU clocks to 500-850 MHz).
  PROC_CMDLINE_FILE="${PROC_CMDLINE_FILE:-/proc/cmdline}"
  CMDLINE_TEXT=""
  if [[ -r "$PROC_CMDLINE_FILE" ]]; then
    CMDLINE_TEXT="$(cat "$PROC_CMDLINE_FILE" 2>/dev/null || true)"
  fi
  if [[ -n "$CMDLINE_TEXT" ]]; then
    _has_efi_rtc_bl=0
    _has_acpi_tad_bl=0
    if [[ "$CMDLINE_TEXT" =~ (^|[[:space:]])initcall_blacklist=([^[:space:]]*,)?efi_rtc_driver_init(,|[[:space:]]|$) ]]; then
      _has_efi_rtc_bl=1
    fi
    if [[ "$CMDLINE_TEXT" =~ (^|[[:space:]])modprobe\.blacklist=([^[:space:]]*,)?acpi_tad(,|[[:space:]]|$) ]]; then
      _has_acpi_tad_bl=1
    fi
    if (( _has_efi_rtc_bl == 1 && _has_acpi_tad_bl == 1 )); then
      ok "Kernel cmdline blacklists efi_rtc_driver_init and acpi_tad (blocks EC mailbox RTC clock latch #391208)"
    elif (( _has_efi_rtc_bl == 1 )); then
      ok "Kernel cmdline blacklists efi_rtc_driver_init (blocks EC mailbox RTC clock latch #391208; consider also adding modprobe.blacklist=acpi_tad)"
    else
      warn "Kernel cmdline lacks 'initcall_blacklist=efi_rtc_driver_init modprobe.blacklist=acpi_tad' — NTP/kernel 11-minute RTC writes can latch GB10 GPU clocks to 500-850 MHz until AC power drain (NVIDIA Forum #391208)."
    fi
    unset _has_efi_rtc_bl _has_acpi_tad_bl
  fi
  CHRONY_RTCSYNC_HITS=()
  for cfile in /etc/chrony/chrony.conf /etc/chrony.conf /etc/chrony/conf.d/*.conf; do
    if [[ -r "$cfile" ]] && grep -Eq '^[[:space:]]*rtcsync([[:space:]]|$)' "$cfile" 2>/dev/null; then
      CHRONY_RTCSYNC_HITS+=("$cfile")
    fi
  done
  if (( ${#CHRONY_RTCSYNC_HITS[@]} > 0 )); then
    warn "chrony 'rtcsync' is enabled in ${CHRONY_RTCSYNC_HITS[*]} — on GB10/DGX Spark this can trigger EC clock latch to 500-850 MHz under load (NVIDIA Forum #391208). Comment out 'rtcsync' and restart chrony; if clocks are already latched low, do a full AC power-off (30s unplugged)."
  elif [[ -f /etc/chrony/chrony.conf || -f /etc/chrony.conf ]]; then
    ok "chrony static config heuristic: 'rtcsync' not found in standard chrony config files"
  fi
  if command -v systemctl >/dev/null 2>&1 && systemctl is-active --quiet systemd-timesyncd 2>/dev/null; then
    if [[ ! "$CMDLINE_TEXT" =~ (^|[[:space:]])initcall_blacklist=([^[:space:]]*,)?efi_rtc_driver_init(,|[[:space:]]|$) ]]; then
      warn "systemd-timesyncd is active without efi_rtc_driver_init blacklisted — kernel 11-minute RTC sync can still trigger GB10 EC clock latch (#391208)."
    fi
  fi

  # 3. Live GPU graphics clock check (note: clocks.max.graphics is VBIOS max; EC latch #391208 appears as 500-850 MHz current clock under load).
  if command -v nvidia-smi >/dev/null 2>&1; then
    CLK_RC=0
    CLK_RAW="$(nvidia-smi --query-gpu=clocks.max.graphics,clocks.current.graphics,utilization.gpu --format=csv,noheader,nounits 2>&1)" || CLK_RC=$?
    CLK_LINE="$(printf '%s\n' "$CLK_RAW" | sed -n '1{s/^[[:space:]]*//;s/[[:space:]]*$//;p;q}')"
    if (( CLK_RC != 0 )) || [[ -z "$CLK_LINE" || "$CLK_LINE" != *,*,* ]]; then
      warn "Could not query GPU graphics clock (exit ${CLK_RC}): ${CLK_LINE:-no output}"
    else
      MAX_GR_CLK="$(printf '%s' "$CLK_LINE" | awk -F',' '{gsub(/[[:space:]]/, "", $1); print $1}')"
      CUR_GR_CLK="$(printf '%s' "$CLK_LINE" | awk -F',' '{gsub(/[[:space:]]/, "", $2); print $2}')"
      GPU_UTIL="$(printf '%s' "$CLK_LINE" | awk -F',' '{gsub(/[[:space:]]/, "", $3); print $3}')"
      if ! _is_uint "$MAX_GR_CLK" || ! _is_uint "$CUR_GR_CLK" || ! _is_uint "$GPU_UTIL"; then
        warn "GPU graphics clock query returned non-numeric fields: '${CLK_LINE}'"
      elif (( ${#CUR_GR_CLK} <= 6 && ${#GPU_UTIL} <= 4 && GPU_UTIL >= 50 && CUR_GR_CLK < 1500 )); then
        warn "GPU graphics clock is only ${CUR_GR_CLK} MHz at ${GPU_UTIL}% utilization (VBIOS max=${MAX_GR_CLK} MHz) — likely GB10 EC clock latch (#391208) or a low static clock cap; full AC power-off clears EC latch."
      else
        ok "GPU graphics clock: VBIOS max=${MAX_GR_CLK} MHz, current=${CUR_GR_CLK} MHz at ${GPU_UTIL}% util (note: EC clock latch #391208 only shows under load as 500-850 MHz)"
      fi
    fi
  fi

  # 4. DGX OS 7.6 kernel 7.0.0-1019 regression & cma=128M / kho=off cmdline check (NVIDIA Forum #383926).
  KREL="$(uname -r 2>/dev/null || true)"
  if [[ "$KREL" == 7.0.0-1019* ]]; then
    warn "Kernel ${KREL} detected (DGX OS 7.6 known slowdown, NVIDIA Forum #383926). Upgrade to 7.0.0-1025+ and add 'cma=128M kho=off' to kernel boot parameters."
  elif [[ "$KREL" == 7.0.0-*-nvidia* ]] && [[ -n "$CMDLINE_TEXT" ]]; then
    CMDLINE="$CMDLINE_TEXT"
    CMA_VAL="$(printf '%s\n' "$CMDLINE" | tr ' ' '\n' | awk -F'=' '/^cma=/ {val=$2} END {print val}')"
    HAS_KHO_OFF=0
    if [[ "$CMDLINE" =~ (^|[[:space:]])kho=off([[:space:]]|$) ]]; then
      HAS_KHO_OFF=1
    fi
    CMA_OK=0
    if [[ -n "$CMA_VAL" ]]; then
      CMA_OK="$(python3 - "$CMA_VAL" <<'PY' 2>/dev/null || echo 0
import re, sys
m = re.fullmatch(r'(\d+)([kKmMgG]?)', sys.argv[1].strip())
if not m:
    print(0); raise SystemExit
val, unit = int(m.group(1)), m.group(2).lower()
mult = {"": 1, "k": 1024, "m": 1024**2, "g": 1024**3}[unit]
print(1 if val * mult >= 128 * 1024 * 1024 else 0)
PY
)"
    fi
    if (( CMA_OK != 1 || HAS_KHO_OFF != 1 )); then
      warn "Kernel ${KREL} boot params need 'cma=128M' (>= 128M) and 'kho=off' (observed cma=${CMA_VAL:-missing}, kho=off:$([[ "$HAS_KHO_OFF" == "1" ]] && echo present || echo missing); NVIDIA Forum #383926)."
    else
      ok "Kernel ${KREL} cmdline includes cma=${CMA_VAL} (>= 128M) and kho=off"
    fi
  elif [[ -n "$KREL" ]]; then
    ok "Kernel: ${KREL}"
  fi

  # 5. Dynamic thermal governor (sparkgov), CPU frequency governor & uptime / cold-boot check (dgx-spark-playbooks#127).
  SPARKGOV_ACTIVE=0
  if command -v pgrep >/dev/null 2>&1 && pgrep -x sparkgov >/dev/null 2>&1; then
    SPARKGOV_ACTIVE=1
    ok "Dynamic thermal governor 'sparkgov' is active"
  else
    ok "Tip: Enntity/sparkgov dynamic 20 Hz CPU+GPU governor outperformed static -lgc 2200 on GB10 (+3.6-5.2% cold prefill, +8.8% C=8 concurrency) while dropping idle TSOC from 57 C -> 51 C"
  fi
  CPUFREQ_DIR="${CPUFREQ_SYSFS_DIR:-/sys/devices/system/cpu}"
  if (( SPARKGOV_ACTIVE == 0 )) && [[ -n "$DETECTED_PCORES" ]]; then
    FIRST_PCORE="${DETECTED_PCORES%%[ ,-]*}"
    GOV_FILE="${CPUFREQ_DIR}/cpu${FIRST_PCORE}/cpufreq/scaling_governor"
    if [[ -r "$GOV_FILE" ]]; then
      PCORE_GOV="$(tr -d '[:space:]' < "$GOV_FILE" 2>/dev/null || true)"
      if [[ "$PCORE_GOV" == "schedutil" || "$PCORE_GOV" == "powersave" || "$PCORE_GOV" == "conservative" ]]; then
        warn "Cortex-X925 P-core governor is static '${PCORE_GOV}' without sparkgov — P-cores can downclock to 338 MHz between 20-30 ms GPU decode steps. Use Enntity/sparkgov (recommended) or 'performance' during inference."
      elif [[ -n "$PCORE_GOV" ]]; then
        ok "Cortex-X925 P-core CPU governor: ${PCORE_GOV}"
      fi
    fi
  fi
  if command -v nvidia-smi >/dev/null 2>&1; then
    PM_RAW="$(nvidia-smi --query-gpu=persistence_mode --format=csv,noheader 2>/dev/null | sed -n '1{s/^[[:space:]]*//;s/[[:space:]]*$//;p;q}' || true)"
    if [[ "$PM_RAW" == "Disabled" ]]; then
      warn "NVIDIA persistence mode is Disabled — enable with 'sudo nvidia-smi -pm 1' so driver state and clock caps survive idle/llama-swap reloads."
    elif [[ "$PM_RAW" == "Enabled" ]]; then
      ok "NVIDIA persistence mode: Enabled"
    fi
  fi
  if [[ -r /proc/uptime ]]; then
    UPTIME_DAYS="$(awk '{printf "%d", $1/86400}' /proc/uptime 2>/dev/null || echo 0)"
    if _is_uint "$UPTIME_DAYS" && (( ${#UPTIME_DAYS} <= 6 && UPTIME_DAYS >= 7 )); then
      warn "Host uptime is ${UPTIME_DAYS} days — if prefill speed has drifted down after warm reboots/long uptime, a full AC cold boot restores full GB10 prefill speed (dgx-spark-playbooks#127)."
    fi
  fi

  # 6. R615/R620 CoherentGPUMemoryMode=numa check (NVIDIA Forum #389131: default/driver mode can cause 22 MB/s load stalls and ~9x slower first inference on GB10).
  NVIDIA_PARAMS_FILE="${NVIDIA_PARAMS_FILE:-/proc/driver/nvidia/params}"
  if _is_uint "${DRIVER_MAJOR:-}" && (( ${#DRIVER_MAJOR} <= 4 && DRIVER_MAJOR >= 615 )) && [[ -r "$NVIDIA_PARAMS_FILE" ]]; then
    COHERENT_MODE="$(awk '/^CoherentGPUMemoryMode:[[:space:]]*/ { sub(/^CoherentGPUMemoryMode:[[:space:]]*/, ""); gsub(/["[:space:]]/, ""); print; exit }' "$NVIDIA_PARAMS_FILE" 2>/dev/null || true)"
    if [[ "$COHERENT_MODE" == "numa" ]]; then
      ok "NVIDIA CoherentGPUMemoryMode: numa (optimal for R615+/R620 GB10 UMA)"
    else
      warn "Driver ${DRIVER_VER} (>= 615) has CoherentGPUMemoryMode='${COHERENT_MODE:-default}' (not 'numa') — can cause 22 MB/s load stalls and slow first inference on DGX Spark (NVIDIA Forum #389131). Fix: echo 'options nvidia NVreg_CoherentGPUMemoryMode=numa' | sudo tee /etc/modprobe.d/99-coherent-numa.conf && sudo update-initramfs -u && sudo reboot"
    fi
  fi

  # 7. vm.swappiness, GB10 kcompactd prefill-stall guard (#1671/#1675), NUMA/VM sysctls, shmem THP & page size checks.
  VM_SWAPPINESS_FILE="${VM_SWAPPINESS_FILE:-/proc/sys/vm/swappiness}"
  if [[ -r "$VM_SWAPPINESS_FILE" ]]; then
    SWAPPINESS="$(tr -d '[:space:]' < "$VM_SWAPPINESS_FILE" 2>/dev/null || true)"
    if _is_uint "$SWAPPINESS" && (( ${#SWAPPINESS} <= 4 )); then
      if (( SWAPPINESS > 10 )); then
        warn "vm.swappiness=${SWAPPINESS} (> 10) on 128 GB UMA — high swappiness can prematurely swap host pages under large LLM + KV cache pressure. Consider: echo 'vm.swappiness=1' | sudo tee /etc/sysctl.d/99-spark-uma.conf && sudo sysctl --system"
      else
        ok "vm.swappiness=${SWAPPINESS} (<= 10, UMA-friendly)"
      fi
    fi
  fi

  # 8. GB10 kcompactd prefill-stall guard (NVIDIA/hyperflare-inference#1671 & #1675: cuts 4K TTFT under compaction 4,011ms -> 1,177ms).
  VM_COMPACT_UNEVICTABLE_FILE="${VM_COMPACT_UNEVICTABLE_FILE:-/proc/sys/vm/compact_unevictable_allowed}"
  if [[ -r "$VM_COMPACT_UNEVICTABLE_FILE" ]]; then
    COMPACT_UNEV="$(tr -d '[:space:]' < "$VM_COMPACT_UNEVICTABLE_FILE" 2>/dev/null || true)"
    if [[ "$COMPACT_UNEV" == "0" ]]; then
      ok "vm.compact_unevictable_allowed=0 (blocks kcompactd migration of mlocked Flare pages; pair with HYPERFLARE_PR_NUMBERS='1302 1675')"
    elif _is_uint "$COMPACT_UNEV"; then
      warn "vm.compact_unevictable_allowed=${COMPACT_UNEV} (default 1) — kcompactd can migrate Flare pages and cause 3-4x GB10 prefill stalls (4,011ms vs 1,177ms, hyperflare-inference#1671/#1675). Fix: echo 'vm.compact_unevictable_allowed=0' | sudo tee /etc/sysctl.d/90-flare.conf && sudo sysctl -p /etc/sysctl.d/90-flare.conf (and build with HYPERFLARE_PR_NUMBERS='1302 1675')."
    fi
  fi
  VM_COMPACT_PROACT_FILE="${VM_COMPACT_PROACT_FILE:-/proc/sys/vm/compaction_proactiveness}"
  if [[ -r "$VM_COMPACT_PROACT_FILE" ]]; then
    COMPACT_PROACT="$(tr -d '[:space:]' < "$VM_COMPACT_PROACT_FILE" 2>/dev/null || true)"
    if [[ "$COMPACT_PROACT" == "0" && "${COMPACT_UNEV:-1}" != "0" ]]; then
      warn "vm.compaction_proactiveness=0 without vm.compact_unevictable_allowed=0 can fragment UMA over hours (#1671); prefer vm.compact_unevictable_allowed=0 + PR #1675."
    fi
  fi

  # 9. AutoNUMA, zone reclaim, shmem THP (eos/src/unix.rs:510), dirty writeback, max_map_count & kernel page size.
  VM_NUMA_BALANCING_FILE="${VM_NUMA_BALANCING_FILE:-/proc/sys/kernel/numa_balancing}"
  if [[ -r "$VM_NUMA_BALANCING_FILE" ]]; then
    NUMA_BAL="$(tr -d '[:space:]' < "$VM_NUMA_BALANCING_FILE" 2>/dev/null || true)"
    if [[ "$NUMA_BAL" == "0" ]]; then
      ok "kernel.numa_balancing=0 (no AutoNUMA hinting faults on coherent UMA)"
    elif _is_uint "$NUMA_BAL"; then
      warn "kernel.numa_balancing=${NUMA_BAL} (expected 0 on GB10 coherent UMA to prevent periodic NUMA hinting faults). Fix: sudo sysctl -w kernel.numa_balancing=0"
    fi
  fi
  VM_ZONE_RECLAIM_FILE="${VM_ZONE_RECLAIM_FILE:-/proc/sys/vm/zone_reclaim_mode}"
  if [[ -r "$VM_ZONE_RECLAIM_FILE" ]]; then
    ZONE_REC="$(tr -d '[:space:]' < "$VM_ZONE_RECLAIM_FILE" 2>/dev/null || true)"
    if _is_uint "$ZONE_REC" && [[ "$ZONE_REC" != "0" ]]; then
      warn "vm.zone_reclaim_mode=${ZONE_REC} (expected 0 on GB10 UMA to avoid stalling local-zone reclaim loops)."
    fi
  fi
  if [[ -r "${THP_DIR}/shmem_enabled" ]]; then
    THP_SHMEM="$(sed -nE 's/.*\[([^]]+)\].*/\1/p' "${THP_DIR}/shmem_enabled" | head -n1)"
    if [[ "$THP_SHMEM" == "never" || "$THP_SHMEM" == "deny" ]]; then
      warn "transparent_hugepage/shmem_enabled=${THP_SHMEM} (eos/src/unix.rs:510 checks shmem_enabled for Selene shared-memory hugepages; consider 'advise' or 'within_size')."
    elif [[ -n "$THP_SHMEM" ]]; then
      ok "Transparent hugepages shmem_enabled=${THP_SHMEM}"
    fi
  fi
  VM_MAX_MAP_FILE="${VM_MAX_MAP_FILE:-/proc/sys/vm/max_map_count}"
  if [[ -r "$VM_MAX_MAP_FILE" ]]; then
    MAX_MAPS="$(tr -d '[:space:]' < "$VM_MAX_MAP_FILE" 2>/dev/null || true)"
    if _is_uint "$MAX_MAPS" && (( ${#MAX_MAPS} <= 9 && MAX_MAPS < 262144 )); then
      warn "vm.max_map_count=${MAX_MAPS} (< 262144) — consider raising to 2097152 for long-context (256K-1M) / multi-mapping workloads."
    fi
  fi
  if command -v getconf >/dev/null 2>&1; then
    HOST_PAGESIZE="$(getconf PAGESIZE 2>/dev/null || true)"
    if _is_uint "$HOST_PAGESIZE"; then
      ok "Kernel base page size: $(( HOST_PAGESIZE / 1024 )) KiB (note: exported HyperFlare cores are page-size specific)"
    fi
  fi
  if command -v systemctl >/dev/null 2>&1 && systemctl is-active --quiet gdm3 2>/dev/null; then
    ok "Note: desktop display manager (gdm3) is active; headless Sparks can reclaim ~2 GiB framebuffer RAM via 'sudo systemctl set-default multi-user.target && sudo systemctl disable gdm3'"
  fi
fi

echo "=== Summary: ${FAIL} failure(s), ${WARN} warning(s) ==="
if (( FAIL > 0 )); then
  exit 1
fi
