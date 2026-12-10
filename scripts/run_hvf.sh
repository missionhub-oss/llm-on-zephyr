#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
ELF="${1:-$ROOT_DIR/build/zephyr/zephyr.elf}"
SMP_ARG="${2:-}"
MODEL="${3:-$ROOT_DIR/models/qwen3-0.6b-q8_0.asmbin}"

CFG_FILE="$(dirname "$ELF")/.config"
CFG_CPUS=""
CFG_MODEL_ADDR=""
if [ -f "$CFG_FILE" ]; then
  CFG_CPUS="$(sed -n 's/^CONFIG_MP_MAX_NUM_CPUS=\([0-9]*\)$/\1/p' "$CFG_FILE" | head -n 1)"
  CFG_MODEL_ADDR="$(sed -n 's/^CONFIG_LLM_MODEL_PHYS_ADDR=//p' "$CFG_FILE" | head -n 1)"
fi

if [ -n "$SMP_ARG" ]; then
  if [ -n "$CFG_CPUS" ] && [ "$SMP_ARG" != "$CFG_CPUS" ]; then
    echo "Error: requested SMP=$SMP_ARG does not match CONFIG_MP_MAX_NUM_CPUS=$CFG_CPUS in $CFG_FILE" >&2
    exit 1
  fi
  SMP="$SMP_ARG"
else
  SMP="${CFG_CPUS:-4}"
fi

RUNNER=()
if command -v taskpolicy >/dev/null 2>&1; then
  RUNNER=(taskpolicy -a -t 0 -l 0)
fi

MODEL_ADDR="${CFG_MODEL_ADDR:-0x90000000}"

exec "${RUNNER[@]}" qemu-system-aarch64 \
  -machine virt,gic-version=3 \
  -accel hvf \
  -cpu host \
  -smp "$SMP" \
  -m 2G \
  -nographic \
  -kernel "$ELF" \
  -device "loader,file=$MODEL,addr=$MODEL_ADDR,force-raw=on"
