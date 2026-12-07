"""End-to-end smoke test & throughput benchmark for Rust csmj_core + PyTorch CUDA."""

import time
import torch
import csmj_core
from csmj_rl.model import ChangshaActorCritic


def main() -> None:
    print("PyTorch:", torch.__version__, "CUDA:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    venv = csmj_core.PyVecEnv(num_envs=256, base_seed=42, num_threads=12)
    obs, oracle, masks, players, dones, br, er = venv.observe()
    print(f"csmj_core OK! actor_obs={obs.shape}, oracle_obs={oracle.shape}, masks={masks.shape}")

    model = ChangshaActorCritic().to(device).eval()
    n_actor = sum(p.numel() for p in model.actor.parameters())
    n_critic = sum(p.numel() for p in model.critic.parameters())
    print(f"Model params: Actor={n_actor/1e6:.2f}M, Critic={n_critic/1e6:.2f}M")

    # Warmup
    with torch.no_grad():
        a, lp, v = model.act(
            torch.from_numpy(obs).to(device),
            torch.from_numpy(oracle).to(device),
            torch.from_numpy(masks).to(device),
        )
        obs, oracle, masks, players, dones, br, er = venv.step(a.cpu().numpy())

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    eps = 0
    with torch.no_grad():
        for _ in range(100):
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                a, lp, v = model.act(
                    torch.from_numpy(obs).to(device, non_blocking=True),
                    torch.from_numpy(oracle).to(device, non_blocking=True),
                    torch.from_numpy(masks).to(device, non_blocking=True),
                )
            obs, oracle, masks, players, dones, br, er = venv.step(a.cpu().numpy())
            eps += int(dones.sum())
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt = time.time() - t0
    print(f"GPU+Rust throughput: {256 * 100 / dt:,.0f} env-steps/sec | {eps} episodes in {dt:.2f}s")


if __name__ == "__main__":
    main()
