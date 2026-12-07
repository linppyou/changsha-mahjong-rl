"""Fast vectorized evaluation against the built-in Rust Heuristic Bot."""

from __future__ import annotations

import numpy as np
import torch

import csmj_core
from .model import ActorNet


@torch.no_grad()
def evaluate_vs_heuristic(
    actor: ActorNet,
    device: torch.device,
    num_games: int = 400,
    num_envs: int = 128,
    num_threads: int = 8,
    seed: int = 999_999,
    deterministic: bool = True,
) -> dict[str, float]:
    """Play `num_games` rounds with 1 neural agent (rotating seat) vs 3 Rust Heuristic Bots."""
    was_training = actor.training
    actor.eval()

    venv = csmj_core.PyVecEnv(num_envs=num_envs, base_seed=seed, num_threads=num_threads)
    # Balanced (hero_seat, dealer) pairs from round 1: dealer=i%4, hero=(i//4)%4
    hero_seats = ((np.arange(num_envs, dtype=np.uint8) // 4) % 4).copy()

    actor_obs, _, masks, players, _, _, _ = venv.observe()

    games_done = 0
    total_base = 0.0
    total_eval = 0.0
    win_games = 0
    lose_games = 0
    draw_games = 0

    while games_done < num_games:
        hero_mask = players == hero_seats
        actions = venv.heuristic_actions()

        if hero_mask.any():
            obs_t = torch.from_numpy(actor_obs[hero_mask]).to(device, non_blocking=True)
            mask_t = torch.from_numpy(masks[hero_mask]).to(device, non_blocking=True)
            logits = actor(obs_t).float().masked_fill(~mask_t, -1e9)
            if deterministic:
                hero_acts = logits.argmax(dim=-1)
            else:
                probs = torch.softmax(logits, dim=-1)
                hero_acts = torch.multinomial(probs, num_samples=1).squeeze(-1)
            actions[hero_mask] = hero_acts.cpu().numpy()

        actor_obs, _, masks, players, dones, base_rew, eval_rew = venv.step(actions)

        if dones.any():
            done_ids = np.flatnonzero(dones)
            for idx in done_ids:
                if games_done >= num_games:
                    break
                hs = int(hero_seats[idx])
                br = float(base_rew[idx, hs])
                er = float(eval_rew[idx, hs])
                total_base += br
                total_eval += er
                if br > 0:
                    win_games += 1
                elif br < 0:
                    lose_games += 1
                else:
                    draw_games += 1
                games_done += 1
                hero_seats[idx] = (hero_seats[idx] + 1) % 4

    if was_training:
        actor.train()

    return {
        "games": float(games_done),
        "avg_base_score": total_base / max(games_done, 1),
        "avg_eval_score": total_eval / max(games_done, 1),
        "win_rate": win_games / max(games_done, 1),
        "lose_rate": lose_games / max(games_done, 1),
        "draw_rate": draw_games / max(games_done, 1),
    }
