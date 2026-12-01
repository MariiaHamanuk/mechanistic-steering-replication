#!/usr/bin/env bash
# One-time setup for the "Observing and Controlling Features in VLAs" replication (LeRobot, PyTorch,
# pi0.5 / SmolVLA + LIBERO) on a vast.ai instance. Safe to re-run.
#   bash setup/vast/setup_lerobot.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")"/../.. && pwd)"
cd "$REPO_ROOT"
# shellcheck disable=SC1091
source "$REPO_ROOT/setup/vast/_conda_env.sh"
ENV_NAME=lerobot
LEROBOT_VERSION=0.7.0
SUDO=""; [ "$(id -u)" -ne 0 ] && SUDO="sudo"

echo "=== [1/4] System packages ==="
export DEBIAN_FRONTEND=noninteractive
$SUDO apt-get update -y
$SUDO apt-get install -y --no-install-recommends build-essential git wget tmux ffmpeg \
  libegl1 libegl-dev libgl1 libgl-dev libglib2.0-0

echo "=== [2/4] Miniconda ==="
if [ ! -x "$CONDA_DIR/bin/conda" ]; then
  wget -q https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O /tmp/miniconda.sh
  bash /tmp/miniconda.sh -b -p "$CONDA_DIR"
fi
load_conda
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main >/dev/null 2>&1 || true
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r >/dev/null 2>&1 || true

echo "=== [3/4] Conda env '$ENV_NAME' (python 3.12, lerobot==$LEROBOT_VERSION) ==="
if ! conda env list | grep -qE "^$ENV_NAME\s"; then
  conda create -y -n "$ENV_NAME" python=3.12
fi
activate_env "$ENV_NAME"
export CMAKE_POLICY_VERSION_MINIMUM=3.5
pip install "lerobot[smolvla,pi,libero]==$LEROBOT_VERSION" scikit-learn matplotlib
# Our code lives in src/: put it on sys.path (no reinstall of our package's deps needed).
echo "$REPO_ROOT/src" > "$(python -c 'import site; print(site.getsitepackages()[0])')/vla_mech_interp_src.pth"

echo "=== [4/4] Sanity check: GPU, lerobot imports, Hugging Face access ==="
python - <<'EOF'
import torch
assert torch.cuda.is_available(), "PyTorch does not see the GPU"
print("GPU:", torch.cuda.get_device_name(0), f"{torch.cuda.get_device_properties(0).total_memory/1e9:.0f} GB")
import lerobot, sklearn  # noqa: F401
from lerobot.policies.pi05.modeling_pi05 import PI05Policy  # noqa: F401
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy  # noqa: F401
from feature_control.hooks import PrefixTap  # noqa: F401
from huggingface_hub import hf_hub_download
for repo in ("HuggingFaceVLA/smolvla_libero", "HuggingFaceTB/SmolVLM2-500M-Instruct", "lerobot/pi05_libero"):
    try:
        hf_hub_download(repo, "config.json")
        print(f"Hugging Face: {repo} is accessible")
    except Exception as e:
        print(f"!! Cannot download {repo}:", type(e).__name__, e)
        print(f"!! If it says gated/401: open https://huggingface.co/{repo}, accept the license,")
        print("!! then run:  hf auth login   (paste a read token)")
print("lerobot", lerobot.__version__, "OK")
EOF

echo
echo "Setup finished. Next: MODEL=smolvla bash setup/vast/run_feature_control.sh smoke   (or MODEL=pi05)"
