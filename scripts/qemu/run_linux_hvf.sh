#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
DISK="${1:-$ROOT/scratch/linux_hvf/debian-13-llama.qcow2}"
LDIR="$(dirname "$DISK")"
CPUS="${2:-4}"
SHARE_DIR="${HOST_SHARE_DIR:-$ROOT}"
NET_ARGS=()
if [[ "${ENABLE_NET:-0}" == "1" ]]; then
  NET_ARGS=(-nic user,model=virtio-net-pci)
else
  NET_ARGS=(-nic none)
fi

mkdir -p "$LDIR"
if [[ ! -f "$LDIR/efivars.fd" ]]; then
  dd if=/dev/zero of="$LDIR/efivars.fd" bs=1m count=64 status=none
fi

exec taskpolicy -a -t 0 -l 0 /opt/homebrew/bin/qemu-system-aarch64 \
  -machine virt,gic-version=3 \
  -accel hvf \
  -cpu host \
  -smp "$CPUS" \
  -m 2G \
  -nographic \
  -drive if=pflash,format=raw,readonly=on,file=/opt/homebrew/share/qemu/edk2-aarch64-code.fd \
  -drive if=pflash,format=raw,file="$LDIR/efivars.fd" \
  -drive if=virtio,format=qcow2,file="$DISK" \
  -virtfs local,path="$SHARE_DIR",mount_tag=hostshare,security_model=none \
  "${NET_ARGS[@]}"
