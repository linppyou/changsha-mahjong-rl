"""Phase 2: Fast online Behavioral Cloning (BC) bootstrap from the built-in Rust Heuristic Bot.

Streams fresh expert decisions directly from `csmj_core.PyVecEnv` without storing huge datasets
on disk, quickly lifting the Actor to near-heuristic play before Phase 3 CTDE-PPO self-play.
"""

from __future__ import annotations

import argparse
import csv
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import csmj_core
from csmj_rl.eval_utils import evaluate_vs_heuristic
from csmj_rl.model import ChangshaActorCritic


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Online BC bootstrap for Changsha Mahjong Actor")
    p.add_argument("--save-dir", type=str, default="runs/bc_v1")
    p.add_argument("--num-envs", type=int, default=256)
    p.add_argument("--num-threads", type=int, default=8)
    p.add_argument("--steps-per-iter", type=int, default=32)
    p.add_argument("--iters", type=int, default=150)
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--d-model", type=int, default=192)
    p.add_argument("--nhead", type=int, default=6)
    p.add_argument("--num-layers", type=int, default=4)
    p.add_argument("--eval-every", type=int, default=25)
    p.add_argument("--eval-games", type=int, default=300)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--compile", action="store_true", help="Enable torch.compile on actor")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    csv_path = save_dir / "bc_metrics.csv"

    model = ChangshaActorCritic(
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.num_layers,
        use_oracle_critic=True,
    ).to(device)

    actor_train = torch.compile(model.actor) if (args.compile and device.type == "cuda") else model.actor
    optimizer = torch.optim.AdamW(model.actor.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.iters, eta_min=args.lr * 0.1)

    n_params = sum(p.numel() for p in model.actor.parameters())
    print(f"[BC] Device={device} (amp={amp_dtype}) | Actor params={n_params/1e6:.2f}M | envs={args.num_envs}")

    venv = csmj_core.PyVecEnv(num_envs=args.num_envs, base_seed=args.seed, num_threads=args.num_threads)
    actor_obs, _, masks, _, _, _, _ = venv.observe()

    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["iter", "total_samples", "loss", "top1_acc", "sps", "eval_base", "eval_wr"])

    total_samples = 0
    best_eval_score = -1e9
    t_start = time.time()

    for it in range(1, args.iters + 1):
        t_iter = time.time()
        obs_list = []
        mask_list = []
        act_list = []

        for _ in range(args.steps_per_iter):
            expert_acts = venv.heuristic_actions()
            # Filter out trivial 1-action states (only keep real decisions where >=2 actions are legal)
            n_legal = masks.sum(axis=1)
            keep = n_legal >= 2
            if keep.any():
                obs_list.append(actor_obs[keep].copy())
                mask_list.append(masks[keep].copy())
                act_list.append(expert_acts[keep].copy())
            actor_obs, _, masks, _, _, _, _ = venv.step(expert_acts)

        obs_np = np.concatenate(obs_list, axis=0)
        mask_np = np.concatenate(mask_list, axis=0)
        act_np = np.concatenate(act_list, axis=0)
        n_samples = obs_np.shape[0]
        total_samples += n_samples

        obs_t = torch.from_numpy(obs_np).to(device, non_blocking=True)
        mask_t = torch.from_numpy(mask_np).to(device, non_blocking=True)
        act_t = torch.from_numpy(act_np).long().to(device, non_blocking=True)

        model.actor.train()
        loss_sum = 0.0
        correct_sum = 0
        count_sum = 0

        for _ in range(args.epochs):
            perm = torch.randperm(n_samples, device=device)
            for start in range(0, n_samples, args.batch_size):
                idx = perm[start : start + args.batch_size]
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
                    logits = actor_train(obs_t[idx]).float().masked_fill(~mask_t[idx], -1e9)
                    loss = F.cross_entropy(logits, act_t[idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.actor.parameters(), 1.0)
                optimizer.step()

                bs = idx.numel()
                loss_sum += float(loss.item()) * bs
                correct_sum += int((logits.argmax(dim=-1) == act_t[idx]).sum().item())
                count_sum += bs

        scheduler.step()
        avg_loss = loss_sum / max(count_sum, 1)
        acc = correct_sum / max(count_sum, 1)
        sps = n_samples / max(time.time() - t_iter, 1e-6)

        eval_base = ""
        eval_wr = ""
        if it % args.eval_every == 0 or it == args.iters:
            ev = evaluate_vs_heuristic(
                model.actor,
                device=device,
                num_games=args.eval_games,
                num_envs=min(128, args.num_envs),
                num_threads=args.num_threads,
                seed=700_000 + it,
                deterministic=True,
            )
            eval_base = f"{ev['avg_base_score']:+.3f}"
            eval_wr = f"{ev['win_rate']*100:.1f}%"
            print(
                f"[BC it={it:4d}/{args.iters}] samples={total_samples:,} | "
                f"loss={avg_loss:.4f} acc={acc*100:.1f}% | {sps:,.0f} samp/s | "
                f"vs Heuristic: base={eval_base} eval2bird={ev['avg_eval_score']:+.2f} wr={eval_wr} "
                f"(elapsed {time.time()-t_start:.0f}s)",
                flush=True,
            )
            ckpt = {
                "model": model.state_dict(),
                "config": model.config_dict(),
                "iter": it,
                "total_samples": total_samples,
                "eval": ev,
            }
            torch.save(ckpt, save_dir / "bc_latest.pt")
            if ev["avg_base_score"] > best_eval_score:
                best_eval_score = ev["avg_base_score"]
                torch.save(ckpt, save_dir / "bc_best.pt")
        elif it % 5 == 0 or it == 1:
            print(
                f"[BC it={it:4d}/{args.iters}] samples={total_samples:,} | "
                f"loss={avg_loss:.4f} acc={acc*100:.1f}% | {sps:,.0f} samp/s",
                flush=True,
            )

        with open(csv_path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([it, total_samples, f"{avg_loss:.5f}", f"{acc:.4f}", f"{sps:.1f}", eval_base, eval_wr])

    print(f"[BC] Done! Best vs-Heuristic avg_base_score={best_eval_score:+.3f}, saved to {save_dir / 'bc_best.pt'}")


if __name__ == "__main__":
    main()
