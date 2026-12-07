#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"
PROJ_DIR="$HOME/changsha-mahjong"
cd "$PROJ_DIR"

echo "=== 1. Checking GPU inside WSL2 ==="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

echo "=== 2. Ensuring Python virtualenv ==="
if [ ! -d "$PROJ_DIR/.venv" ]; then
    uv venv "$PROJ_DIR/.venv" --python 3.12 || uv venv "$PROJ_DIR/.venv"
fi
source "$PROJ_DIR/.venv/bin/activate"

echo "=== 3. Ensuring Python dependencies (numpy + torch CUDA) ==="
python -c "import numpy" 2>/dev/null || uv pip install numpy
python -c "import torch; assert torch.cuda.is_available()" 2>/dev/null || \
    uv pip install torch --index-url https://download.pytorch.org/whl/cu124

echo "=== 4. Building zero-dep Rust shared library (libcsmj_core.so) ==="
cd "$PROJ_DIR/csmj_core"
cargo build --release

echo "=== 5. End-to-end CUDA + csmj_core sanity check ==="
cd "$PROJ_DIR"
PYTHONPATH=python python -c "
import time, torch, csmj_core
from csmj_rl.model import ChangshaActorCritic
print('PyTorch:', torch.__version__, 'CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0))
venv = csmj_core.PyVecEnv(256, 42, 12)
obs, oracle, masks, players, dones, br, er = venv.observe()
print('csmj_core OK! actor_obs:', obs.shape, 'oracle_obs:', oracle.shape, 'masks:', masks.shape)
m = ChangshaActorCritic().cuda()
t0 = time.time()
with torch.no_grad():
    for _ in range(50):
        a, lp, v = m.act(torch.from_numpy(obs).cuda(), torch.from_numpy(oracle).cuda(), torch.from_numpy(masks).cuda())
        obs, oracle, masks, players, dones, br, er = venv.step(a.cpu().numpy())
dt = time.time() - t0
print(f'GPU+Rust end-to-end speed: {256*50/dt:,.0f} env-steps/sec ({dt:.2f}s)')
"
