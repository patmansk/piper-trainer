#!/usr/bin/env bash
# piper-trainer launcher.
#
#   ./run.sh build                        # build the VARIANT image
#   ./run.sh build --no-cache             # extra args pass through to the build
#   ./run.sh doctor
#   ./run.sh init /workspace/marvin --name marvin
#   ./run.sh prepare /workspace/marvin --tier medium
#   ./run.sh serve                        # API + Bones UI on :8000 (next free
#                                         #   port if busy; API_PORT pins it)
#
# Handles the runtime differences that compose files get wrong:
#   - rootless podman: no --user (host UID already maps to container root);
#     adding --user breaks writes to the mounted volume
#   - rootful docker:  --user is required or every file lands root-owned
#   - AMD:   --device /dev/kfd --device /dev/dri, plus supplementary groups
#            (podman resolves group NAMES inside the container, where Debian
#            has no 'render' group -> use keep-groups on podman, numeric GIDs
#            on docker)
#   - SELinux: :Z on the volume mount
#
# Env:
#   WORKSPACE  host directory to mount at /workspace   (default: ./workspace)
#   VARIANT    rocm | cuda | cpu                       (default: rocm)
#   IMAGE      override the full image reference
#   ENGINE     podman | docker                         (default: autodetect)
#   API_PORT   host port for `serve`                   (default: 8000; unset
#                        + busy -> first free port upward)
#   ROCM_TORCH_VERSION   torch pin for `build`         (default: 2.10.0; must
#                        exist on the rolling gfx1151 index — see Dockerfile)
#   ROCM_ARCH            GPU architecture, e.g. gfx1100 (default: autodetect;
#                        picks the torch index and pin for `build`)
#   HIP_VISIBLE_DEVICES  GPU index to use (default: the largest AMD GPU, so a
#                        Ryzen's integrated graphics is never picked)
#   VOICE_CLONE_URL      ElevenLabs-compatible speech server to synthesize
#                        datasets from, e.g. http://192.168.1.10:3900
#   VOICE_CLONE_KEY_FILE file holding that server's API key
#   HOMEASSISTANT_DEPLOY set to 1 when contrib/homeassistant is installed;
#                        shows the "install in Home Assistant" button
#   SHELL_IN   set to 1 to drop into a shell instead of running the CLI

set -euo pipefail

WORKSPACE="${WORKSPACE:-$PWD/workspace}"
VARIANT="${VARIANT:-rocm}"
IMAGE="${IMAGE:-piper-trainer:${VARIANT}}"

if [[ -z "${ENGINE:-}" ]]; then
    if command -v podman >/dev/null 2>&1; then ENGINE=podman
    elif command -v docker >/dev/null 2>&1; then ENGINE=docker
    else echo "need podman or docker on PATH" >&2; exit 1
    fi
fi

# ----------------------------------------------------------------- AMD GPU
# The kernel lists every AMD GPU under kfd/topology: gfx_target_version
# 110000 is gfx1100, 110501 is gfx1151. Picks the one with the most SIMDs
# (the discrete card) and its index among the GPU nodes, which is the index
# HIP uses. Prints "<arch> <index>", or nothing without an AMD GPU.
detect_amd() {
    local f simd ver best=0 idx=0 arch="" pick=0
    for f in $(ls -v /sys/class/kfd/kfd/topology/nodes/*/properties 2>/dev/null); do
        simd="$(awk '$1=="simd_count"{print $2}' "$f")"
        ver="$(awk '$1=="gfx_target_version"{print $2}' "$f")"
        [[ "${simd:-0}" -gt 0 ]] || continue
        if (( simd > best )); then
            best=$simd; pick=$idx
            arch="$(printf 'gfx%d%x%x' $((ver / 10000)) $((ver / 100 % 100)) $((ver % 100)))"
        fi
        idx=$((idx + 1))
    done
    [[ -n "$arch" ]] && echo "$arch $pick"
    return 0
}
if [[ "$VARIANT" == "rocm" ]]; then
    read -r amd_arch amd_index <<<"$(detect_amd) " || true
    ROCM_ARCH="${ROCM_ARCH:-${amd_arch:-gfx1151}}"
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ----------------------------------------------------------------- build
# `./run.sh build` maps VARIANT to the right index + pin. Only ROCm needs
# explicit build args: the Dockerfile defaults already match CUDA/CPU
# (2.6.0 on cu124/cpu), while the rolling gfx1151 nightly index carries
# different generations entirely (see the torch-layer NOTE in the
# Dockerfile). The pin here mirrors docker-compose.yml's rocm profile.
if [[ "${1:-}" == "build" ]]; then
    shift
    bargs=()
    if [[ "$VARIANT" == "rocm" ]]; then
        if [[ "$ROCM_ARCH" == "gfx1151" ]]; then
            index=https://rocm.nightlies.amd.com/v2/gfx1151/; pin=2.10.0; keep=""
        else
            # PyTorch's own stable ROCm wheels; verified on gfx1100 (RX 7900)
            index=https://download.pytorch.org/whl/rocm6.4; pin=2.9.1; keep="$ROCM_ARCH"
        fi
        echo "building for $ROCM_ARCH" >&2
        bargs+=(
            --build-arg "TORCH_INDEX_URL=${ROCM_TORCH_INDEX_URL:-$index}"
            --build-arg "TORCH_VERSION=${ROCM_TORCH_VERSION:-$pin}"
            --build-arg "ROCM_KEEP_ARCH=$keep")
    fi
    exec "$ENGINE" build "${bargs[@]}" -t "$IMAGE" "$@" "$SCRIPT_DIR"
fi

mkdir -p "$WORKSPACE"
WORKSPACE="$(cd "$WORKSPACE" && pwd)"

args=(--rm)
# No terminal when started from a desktop icon or a systemd unit
if [[ -t 0 && -t 1 ]]; then args+=(-it); fi

# ---------------------------------------------------------------- user / uid
rootless=0
if [[ "$ENGINE" == "podman" ]]; then
    # `podman info` reports rootless directly; fall back to euid
    if podman info --format '{{.Host.Security.Rootless}}' 2>/dev/null | grep -qi true; then
        rootless=1
    elif [[ "$(id -u)" != "0" ]]; then
        rootless=1
    fi
fi

if [[ "$rootless" == "1" ]]; then
    # Deliberately NO --user: host UID already maps to container root, so
    # files created on the volume come out owned by the invoking user.
    :
else
    args+=(--user "$(id -u):$(id -g)")
fi

# --------------------------------------------------------------- accelerator
case "$VARIANT" in
  rocm)
    args+=(--device /dev/kfd --device /dev/dri --security-opt seccomp=unconfined)
    # One GPU only: ROCm would otherwise also enumerate the CPU's graphics.
    args+=(-e "HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES:-${amd_index:-0}}")
    # RDNA3 (gfx110x): SDMA copies end in a GPU memory access fault during
    # training on ROCm 6.4; blit kernels are stable.
    if [[ "$ROCM_ARCH" == gfx110* ]]; then
        args+=(-e "HSA_ENABLE_SDMA=${HSA_ENABLE_SDMA:-0}")
    fi
    if [[ "$ENGINE" == "podman" ]]; then
        args+=(--group-add keep-groups)
    else
        for g in video render; do
            gid="$(getent group "$g" | cut -d: -f3 || true)"
            [[ -n "$gid" ]] && args+=(--group-add "$gid")
        done
    fi
    ;;
  cuda)
    if [[ "$ENGINE" == "podman" ]]; then
        args+=(--device nvidia.com/gpu=all)
    else
        args+=(--gpus all)
    fi
    ;;
  cpu) ;;
  *) echo "unknown VARIANT: $VARIANT (rocm|cuda|cpu)" >&2; exit 1 ;;
esac

# -------------------------------------------------------------------- volume
mount_opts=""
if command -v getenforce >/dev/null 2>&1 && [[ "$(getenforce)" != "Disabled" ]]; then
    mount_opts=":Z"
fi
args+=(-v "${WORKSPACE}:/workspace${mount_opts}")

# ------------------------------------------------- voice clone server, deploy
if [[ -n "${VOICE_CLONE_URL:-}" ]]; then
    args+=(-e "VOICE_CLONE_URL=$VOICE_CLONE_URL")
fi
if [[ -n "${VOICE_CLONE_KEY_FILE:-}" ]]; then
    # Read here and handed over by name only, so the key shows up neither in
    # the process list nor on the volume. KEY=value files work too.
    VOICE_CLONE_KEY="$(head -n1 "$VOICE_CLONE_KEY_FILE" | sed 's/^[A-Z_]\+=\(.\+\)/\1/')"
    export VOICE_CLONE_KEY
    args+=(-e VOICE_CLONE_KEY)
fi
if [[ -n "${HOMEASSISTANT_DEPLOY:-}" ]]; then
    args+=(-e "HOMEASSISTANT_DEPLOY=$HOMEASSISTANT_DEPLOY")
fi
if [[ -n "${CONTAINER_NAME:-}" ]]; then args+=(--name "$CONTAINER_NAME" --replace); fi

# training and Whisper both want more than the 64 MB default
args+=(--shm-size 8g)

# ----------------------------------------------------------------- serve
# `./run.sh serve` publishes API_PORT and defaults the container-internal
# listener to 0.0.0.0 (127.0.0.1 inside a container is unreachable from the
# host). An explicit --host on the command line always wins.
#
# Host port: 8000 by default. With API_PORT UNSET, a busy port shifts the
# publish to the next free one (8001, 8002, ...) and says so — 8000 is
# everyone's default and conflicts are routine. An explicit API_PORT is
# used verbatim instead: pinning means pinning, and docker fails loudly
# on a busy pinned port rather than quietly serving elsewhere.
# The publish target on the HOST side defaults to 127.0.0.1: the API has no
# auth and can spawn jobs, so it is not offered to the LAN by default. Set
# API_BIND=0.0.0.0 to expose it to your network deliberately (design §7:
# the supported path is localhost / VPN).

# bash-only probe; no nc/lsof dependency. A connect that succeeds means
# something is listening.
port_busy() {
    (exec 3<>"/dev/tcp/127.0.0.1/$1") 2>/dev/null
}

if [[ "${1:-}" == "serve" ]]; then
    host_port="${API_PORT:-8000}"
    if [[ -z "${API_PORT:-}" ]]; then
        for _ in {1..100}; do
            port_busy "$host_port" || break
            host_port=$((host_port + 1))
        done
        if port_busy "$host_port"; then
            echo "no free port in 8000-8099; set API_PORT explicitly" >&2
            exit 1
        fi
        [[ "$host_port" == 8000 ]] || \
            echo "note: 8000 busy — publishing the UI/API on port ${host_port} instead (set API_PORT to pin it)" >&2
    fi
    args+=(-p "${API_BIND:-127.0.0.1}:${host_port}:8000")
    host_set=0
    for a in "$@"; do
        case "$a" in --host|--host=*) host_set=1 ;; esac
    done
    [[ "$host_set" == "0" ]] && set -- "$@" --host 0.0.0.0
fi

if [[ "${SHELL_IN:-0}" == "1" ]]; then
    args+=(--entrypoint /bin/bash)
    exec "$ENGINE" run "${args[@]}" "$IMAGE"
fi

exec "$ENGINE" run "${args[@]}" "$IMAGE" "$@"
