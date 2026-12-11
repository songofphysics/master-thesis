#!/usr/bin/env bash
# =============================================================================
# setup.sh: install everything the CV quantum neural network code needs. Run it
# from bash (Git Bash on Windows, or any Linux/macOS terminal):
#
#     bash setup.sh                      # install into D:\Software (Windows) or ~/Software
#     bash setup.sh --prefix /e/Tools    # somewhere else
#     bash setup.sh --cpu-only           # CPU build of PyTorch, skip the GPU checks
#
# It checks each requirement and installs only what is missing, so it is safe
# to run again at any time (e.g. after pulling new code):
#
#   1. uv, a small program that installs Python and Python packages. An uv on
#      your PATH is used; otherwise the official release is downloaded,
#      checked against its published SHA-256, and unpacked into the prefix.
#   2. Python 3.12 or 3.13. A suitable Python already on the computer is used;
#      otherwise uv downloads one into the prefix. A virtual environment for
#      this project is made in <prefix>/venvs/master_thesis.
#   3. GPU: checks the NVIDIA driver. The driver itself cannot be installed
#      from a script; if it is missing or too old you get a link.
#   4. Python packages: PyTorch 2.14.1 (the CUDA 12.6 build with a working
#      NVIDIA driver, else the CPU build) and the pinned versions in
#      requirements.txt, then this project's own package (cvqnn).
#   5. A short check: the package imports, and with a GPU one small
#      network layer runs on it.
#
# Python, the packages, their download cache and Matplotlib's font cache all
# go into the prefix; nothing is written to C: except temporary files.
# Afterwards use ./run.sh (see `bash run.sh help`).
# =============================================================================
set -euo pipefail

TORCH_VERSION="2.14.1"           # last release with CUDA 12.6 builds (GTX 10xx support)
PYTHON_RANGE=">=3.12,<3.14"
PREFIX=""
CPU_ONLY=0

usage() { sed -n '2,30p' "$0" | sed 's/^# \{0,1\}//'; }
while [ $# -gt 0 ]; do
    case "$1" in
        --prefix) PREFIX="$2"; shift 2 ;;
        --prefix=*) PREFIX="${1#*=}"; shift ;;
        --cpu-only) CPU_ONLY=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown option: $1"; usage; exit 1 ;;
    esac
done

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
say()  { printf '\n\033[1m==> %s\033[0m\n' "$*"; }
ok()   { printf '    \033[32mok\033[0m  %s\n' "$*"; }
warn() { printf '    \033[33m!!\033[0m  %s\n' "$*"; }
die()  { printf '\n\033[31mError:\033[0m %s\n' "$*" >&2; exit 1; }

# ---------------------------------------------------------------------------
# Where are we?
case "$(uname -s)" in
    MINGW*|MSYS*|CYGWIN*) OS=windows ;;
    Linux)                OS=linux ;;
    Darwin)               OS=mac ;;
    *) die "unsupported system $(uname -s)" ;;
esac
ARCH="$(uname -m)"
EXE=""; [ "$OS" = windows ] && EXE=".exe"

# Paths handed to Windows programs must be native (D:/Software/...).
native() { if [ "$OS" = windows ] && command -v cygpath >/dev/null 2>&1; then cygpath -m "$1"; else printf '%s' "$1"; fi; }

if [ -z "$PREFIX" ]; then
    if [ "$OS" = windows ]; then
        [ -d /d ] || die "drive D: was not found. Choose a folder with: bash setup.sh --prefix /e/Software"
        PREFIX="/d/Software"
    else
        PREFIX="$HOME/Software"
    fi
fi
mkdir -p "$PREFIX"
PREFIX="$(cd "$PREFIX" && pwd)"
say "Installing into $(native "$PREFIX")"

# Everything uv and pip download or install stays in the prefix.
export UV_CACHE_DIR="$(native "$PREFIX/uv-cache")"
export UV_PYTHON_INSTALL_DIR="$(native "$PREFIX/python")"
export UV_PYTHON_PREFERENCE=system          # use an installed Python when one fits
export UV_LINK_MODE=copy                    # no hard links across drives
export MPLCONFIGDIR="$(native "$PREFIX/matplotlib-cache")"
VENV="$PREFIX/venvs/master_thesis"

# ---------------------------------------------------------------------------
# 1. uv
say "1/5  uv (installer for Python and packages)"
UV=""
if command -v uv >/dev/null 2>&1; then
    UV="$(command -v uv)"
    ok "using the uv already on your PATH ($("$UV" --version))"
elif [ -x "$PREFIX/uv/uv$EXE" ]; then
    UV="$PREFIX/uv/uv$EXE"
    ok "found $("$UV" --version) in $(native "$PREFIX/uv")"
else
    case "$OS-$ARCH" in
        windows-*)                 file="uv-x86_64-pc-windows-msvc.zip" ;;
        linux-x86_64)              file="uv-x86_64-unknown-linux-gnu.tar.gz" ;;
        linux-aarch64)             file="uv-aarch64-unknown-linux-gnu.tar.gz" ;;
        mac-arm64)                 file="uv-aarch64-apple-darwin.tar.gz" ;;
        mac-x86_64)                file="uv-x86_64-apple-darwin.tar.gz" ;;
        *) die "no uv build for $OS/$ARCH; install Python 3.12 and uv yourself" ;;
    esac
    command -v curl >/dev/null 2>&1 || die "curl is needed to download uv"
    url="https://github.com/astral-sh/uv/releases/latest/download/$file"
    tmp="$PREFIX/.download-uv"; rm -rf "$tmp"; mkdir -p "$tmp/x"
    echo "    downloading $url"
    curl -fL --retry 3 --progress-bar -o "$tmp/$file" "$url" || die "download failed: $url"
    if curl -fsSL --retry 3 -o "$tmp/sum" "$url.sha256"; then
        want="$(awk '{print $1}' "$tmp/sum")"
        if command -v sha256sum >/dev/null 2>&1; then got="$(sha256sum "$tmp/$file" | awk '{print $1}')"
        else got="$(shasum -a 256 "$tmp/$file" | awk '{print $1}')"; fi
        [ "$want" = "$got" ] || die "checksum mismatch for $file (expected $want, got $got)"
        ok "checksum verified"
    else
        warn "could not download the checksum; skipping verification"
    fi
    case "$file" in
        *.zip)
            if command -v unzip >/dev/null 2>&1; then unzip -q "$tmp/$file" -d "$tmp/x"
            else powershell.exe -NoProfile -Command "Expand-Archive -LiteralPath '$(native "$tmp/$file")' -DestinationPath '$(native "$tmp/x")'"; fi ;;
        *) tar -xzf "$tmp/$file" -C "$tmp/x" ;;
    esac
    found="$(find "$tmp/x" -type f -name "uv$EXE" | head -n1)"
    [ -n "$found" ] || die "unexpected archive layout in $file"
    mkdir -p "$PREFIX/uv"
    cp "$(dirname "$found")"/uv* "$PREFIX/uv/"
    chmod +x "$PREFIX/uv/uv$EXE" 2>/dev/null || true
    rm -rf "$tmp"
    UV="$PREFIX/uv/uv$EXE"
    ok "installed $("$UV" --version) into $(native "$PREFIX/uv")"
fi

# ---------------------------------------------------------------------------
# 2. Python and the virtual environment
say "2/5  Python 3.12 or 3.13"
if [ "$OS" = windows ]; then PY="$VENV/Scripts/python.exe"; else PY="$VENV/bin/python"; fi
if [ -x "$PY" ] && "$PY" -c 'import sys; sys.exit(not ((3, 12) <= sys.version_info[:2] < (3, 14)))' 2>/dev/null; then
    ok "environment exists: $(native "$VENV") ($("$PY" --version))"
else
    rm -rf "$VENV"
    # uv takes a Python already on the computer if one fits the range and
    # otherwise downloads one into $UV_PYTHON_INSTALL_DIR.
    "$UV" venv --python "$PYTHON_RANGE" "$(native "$VENV")" || die "could not create the environment"
    ok "created $(native "$VENV") ($("$PY" --version))"
fi
pip_install() { "$UV" pip install --python "$(native "$PY")" "$@"; }

# ---------------------------------------------------------------------------
# 3. NVIDIA driver
say "3/5  GPU"
GPU=0
if [ "$CPU_ONLY" = 1 ]; then
    ok "--cpu-only: skipping the GPU"
elif command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
    name="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1)"
    drv="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -n1)"
    cuda="$(nvidia-smi | sed -n 's/.*CUDA Version: *\([0-9][0-9.]*\).*/\1/p' | head -n1)"
    ok "$name, driver $drv (supports CUDA ${cuda:-?})"
    major="${cuda%%.*}"; minor="${cuda#*.}"; minor="${minor%%.*}"
    if [ -n "$cuda" ] && { [ "$major" -lt 12 ] || { [ "$major" -eq 12 ] && [ "${minor:-0}" -lt 6 ]; }; }; then
        warn "this driver supports CUDA $cuda, but PyTorch's GPU build needs CUDA 12.6 or newer."
        warn "Update the driver from https://www.nvidia.com/Download/index.aspx and run setup.sh again."
        warn "Continuing with the CPU build of PyTorch for now."
    else
        GPU=1
    fi
else
    warn "no NVIDIA GPU driver found (nvidia-smi is missing). Everything will run on the CPU."
    warn "If this computer has an NVIDIA GPU, install the driver from https://www.nvidia.com/Download/index.aspx"
fi
if [ "$GPU" = 1 ]; then VARIANT="cu126"; else VARIANT="cpu"; fi
[ -n "${TORCH_INDEX:-}" ] && TORCH_INDEX_OVERRIDDEN=1
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/$VARIANT}"   # overridable, e.g. for a mirror

# ---------------------------------------------------------------------------
# 4. Packages (uv skips everything that is already installed)
say "4/5  Python packages"
have="$("$PY" -c 'import torch; print(torch.__version__)' 2>/dev/null || true)"
if [ "$have" = "$TORCH_VERSION+$VARIANT" ] || { [ "$have" = "$TORCH_VERSION" ] && { [ "$OS" = mac ] || [ -n "${TORCH_INDEX_OVERRIDDEN:-}" ]; }; }; then
    ok "PyTorch $have"
else
    [ -n "$have" ] && echo "    replacing PyTorch $have by $TORCH_VERSION+$VARIANT"
    echo "    installing PyTorch $TORCH_VERSION ($VARIANT build; the GPU build is a download of about 2.5 GB)"
    if [ "$OS" = mac ]; then
        pip_install --reinstall-package torch "torch==$TORCH_VERSION"
    else
        pip_install --reinstall-package torch "torch==$TORCH_VERSION" --index-url "$TORCH_INDEX" \
            --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match
    fi
    ok "PyTorch $("$PY" -c 'import torch; print(torch.__version__)')"
fi
# torch is already satisfied, so this adds only the other pinned packages
pip_install -r "$(native "$HERE/requirements.txt")"
ok "requirements.txt"
pip_install --no-deps -e "$(native "$HERE")"
ok "cvqnn (this folder, editable: code changes take effect without reinstalling)"

# Remember the settings for run.sh.
cat > "$HERE/.env.sh" <<EOF
# Written by setup.sh on $(date). Sourced by run.sh.
export CV_PYTHON="$PY"
export UV_CACHE_DIR="$UV_CACHE_DIR"
export MPLCONFIGDIR="$MPLCONFIGDIR"
export CV_GPU=$GPU
EOF

# ---------------------------------------------------------------------------
# 5. Checks
say "5/5  Checks"
cd "$HERE"
"$PY" -c 'import cvqnn; print("    cvqnn", cvqnn.__version__, "imports")' \
    || die "the cvqnn package could not be imported (see the message above)"
if [ "$GPU" = 1 ]; then
    "$PY" - <<'EOF2' || die "PyTorch cannot use the GPU (see above). Run 'bash setup.sh --cpu-only' to work on the CPU meanwhile."
import torch
from cvqnn import device as dv, measure, states
assert torch.cuda.is_available(), "torch.cuda.is_available() is False"
major, minor = torch.cuda.get_device_capability()
arch = f"sm_{major}{minor}"
assert arch in torch.cuda.get_arch_list(), f"this PyTorch build has no kernels for {arch}"
gpu = torch.device("cuda")
s = states.vacuum(1, 20, batch_shape=(60, 300), device=gpu)
x = torch.linspace(-2, 2, 300, dtype=torch.float64, device=gpu)
s = states.kerr(states.displace(s, x, 0.0), torch.full((60, 1), 0.1, dtype=torch.float64, device=gpu))
measure.quad_mean(s)
torch.cuda.synchronize()
print(f"    {dv.describe(gpu)}: test layer on the GPU ok")
EOF2
fi
ok "all done. Next: bash run.sh test"
