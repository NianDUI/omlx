#!/usr/bin/env bash
# Build the current checkout, replace the local macOS app, and restart its server.
set -euo pipefail

if [[ "${1:-}" == "--help" && $# -eq 1 ]]; then
    echo "Usage: $0"
    echo "Build, replace, and restart /Applications/oMLX.app."
    echo "Set PYTHON_BIN to use an existing Python 3.11 build environment."
    exit 0
fi
if [[ $# -ne 0 ]]; then
    echo "Usage: $0 [--help]" >&2
    exit 2
fi

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$script_dir/../../.." && pwd)"
target=/Applications/oMLX.app
work=/Applications/.omlx-local-upgrade
candidate="$work/oMLX.app"
launcher='^/Applications/oMLX\.app/Contents/MacOS/oMLX$'
lsregister=/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister
recovery_dir=""
cutover=0
verified=0

run_cli() {
    # Running -m from the checkout could import the worktree instead of the app.
    (cd / && unset PYTHONPATH PYTHONHOME && "$target/Contents/MacOS/omlx-cli" "$@")
}

app_running() {
    pgrep -f "$launcher" >/dev/null
}

wait_for_exit() {
    local attempt
    for attempt in {1..40}; do
        if ! app_running; then return 0; fi
        sleep 0.25
    done
    echo "oMLX did not exit after stopping its server." >&2
    return 1
}

stop_app() {
    if ! app_running; then return 0; fi
    run_cli stop || return
    local pids
    pids="$(pgrep -f "$launcher" || true)"
    if [[ -n "$pids" ]]; then
        while read -r pid; do kill -TERM "$pid" 2>/dev/null || true; done <<< "$pids"
    fi
    wait_for_exit
}

launch_app() {
    "$lsregister" -f "$target" || return
    local attempt
    for attempt in 1 2 3; do
        if app_running || open -n -g -j "$target"; then break; fi
        sleep 1
    done
    run_cli start --timeout 45
}

cleanup() {
    local code=$?
    trap - EXIT INT TERM
    if [[ "$cutover" == 1 && "$verified" == 0 ]]; then
        set +e
        if [[ -n "$recovery_dir" && -d "$recovery_dir/oMLX.app" ]]; then
            if [[ -d "$target" ]]; then
                if ! stop_app; then
                    echo "Could not stop the replacement. Previous app: $recovery_dir/oMLX.app" >&2
                    exit 1
                fi
                if ! mv "$target" "$work/failed-oMLX.app"; then
                    echo "Could not move the replacement. Previous app: $recovery_dir/oMLX.app" >&2
                    exit 1
                fi
            fi
            if ! mv "$recovery_dir/oMLX.app" "$target"; then
                echo "Could not restore the previous app from $recovery_dir/oMLX.app" >&2
                exit 1
            fi
        fi
        if launch_app; then
            echo "Upgrade failed. The previous app and server were restored." >&2
        else
            echo "Upgrade failed. The previous app was restored, but its server did not start." >&2
        fi
    fi
    if [[ -n "$recovery_dir" ]]; then rmdir "$recovery_dir" 2>/dev/null || true; fi
    rm -rf "$work"
    exit "$code"
}

if [[ "$(uname -s)" != Darwin || ! -x "$target/Contents/MacOS/omlx-cli" ]]; then
    echo "This script upgrades an existing macOS installation at $target." >&2
    exit 1
fi
if ! mkdir "$work"; then
    echo "Cannot acquire the installation directory $work." >&2
    exit 1
fi
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
cd "$repo"

if [[ -z "${PYTHON_BIN:-}" ]]; then
    nanobind="$(awk -F '"' '/^[[:space:]]*"nanobind==/ {print $2; exit}' pyproject.toml)"
    if [[ -z "$nanobind" ]]; then
        echo "Cannot find the nanobind build pin in pyproject.toml." >&2
        exit 1
    fi
    uv venv --python 3.11 "$work/build-python"
    PYTHON_BIN="$work/build-python/bin/python3"
    uv pip install --python "$PYTHON_BIN" pip setuptools wheel venvstacks "$nanobind"
fi
PYTHON_BIN="$(command -v "$PYTHON_BIN")"
export PYTHON_BIN
export PATH="$(dirname "$PYTHON_BIN"):$PATH"

# The fork bundles OptiQ for Mage-VL. Its package metadata caps Transformers
# below oMLX's minimum; keep the Transformers range from the server requirements.
if [[ -z "${UV_OVERRIDE:-}" ]]; then
    "$PYTHON_BIN" - "$work/dependency-overrides.txt" <<'PY'
from pathlib import Path
import sys
import tomllib

project = tomllib.loads(Path("pyproject.toml").read_text())["project"]
if any(req.startswith("mlx-optiq") for req in project["optional-dependencies"]["bundle"]):
    transformers = next(req for req in project["dependencies"] if req.startswith("transformers"))
    Path(sys.argv[1]).write_text(transformers + "\n")
PY
    if [[ -f "$work/dependency-overrides.txt" ]]; then
        export UV_OVERRIDE="$work/dependency-overrides.txt"
    fi
fi

OMLX_NEXT_OUT="$work" "$script_dir/build.sh" release --with-custom-kernel
codesign --verify --strict "$candidate"
(cd / && unset PYTHONPATH PYTHONHOME && "$candidate/Contents/MacOS/omlx-cluster-python" - <<'PY'
from omlx.custom_kernels import native_kernel_status
from omlx.server import app

kernels = native_kernel_status()
if not kernels or not all(kernel["available"] for kernel in kernels.values()):
    raise SystemExit(f"Bundled kernel validation failed: {kernels}")
if "/v1/images/generations" in app.openapi()["paths"]:
    from mflux.models.flux2.variants import Flux2Klein
    from optiq.vlm import get_frontend

    if not callable(get_frontend("mage_vl")):
        raise SystemExit("The bundled OptiQ Mage-VL frontend is unavailable.")
print("Bundled runtime and native kernels verified.")
PY
)

backup_root="$HOME/Library/Application Support/oMLX/Local App Backups"
mkdir -p "$backup_root"
recovery_dir="$(mktemp -d "$backup_root/upgrade.XXXXXX")"
cutover=1
stop_app
mv "$target" "$recovery_dir/oMLX.app"
mv "$candidate" "$target"
launch_app

(cd / && unset PYTHONPATH PYTHONHOME && "$target/Contents/MacOS/omlx-cluster-python" - <<'PY'
import json
import time
import urllib.request

from omlx.cli import _send_app_control

server = _send_app_control("status")
host = server["host"]
if host in ("0.0.0.0", ""):
    host = "127.0.0.1"
elif host == "::":
    host = "::1"
if ":" in host:
    host = f"[{host}]"
url = f"http://{host}:{server['port']}/health"
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
for attempt in range(10):
    try:
        with opener.open(url, timeout=2) as response:
            health = json.load(response)
        if health.get("status") == "healthy":
            print(f"oMLX is healthy on port {server['port']}.")
            break
    except OSError:
        pass
    time.sleep(1)
else:
    raise SystemExit(f"Health check failed: {url}")
PY
)
verified=1

old_version="$(/usr/libexec/PlistBuddy -c 'Print CFBundleShortVersionString' "$recovery_dir/oMLX.app/Contents/Info.plist")"
trash_path="$HOME/.Trash/oMLX $old_version ($(basename "$recovery_dir")).app"
if [[ -d "$HOME/.Trash" && ! -e "$trash_path" ]] && mv -n "$recovery_dir/oMLX.app" "$trash_path" &&
    [[ ! -e "$recovery_dir/oMLX.app" && -d "$trash_path" ]]; then
    echo "Previous app moved to Trash: $trash_path"
else
    echo "New app is running. Previous app remains at $recovery_dir/oMLX.app" >&2
    exit 1
fi
/usr/libexec/PlistBuddy -c 'Print CFBundleShortVersionString' "$target/Contents/Info.plist"
