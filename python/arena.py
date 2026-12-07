"""Head-to-Head Cross-Table Arena for comparing two Changsha Mahjong AI checkpoints.

Strictly unbiased seat rotation with standard-error (SE) and z-score significance tests:
1. 2v2 Cross-Table Match (2x Model A seated opposite vs 2x Model B, rotating parity every round)
2. 1v3 Invasion Matches (1x A vs 3x B, and 1x B vs 3x A)
3. Benchmark both models vs 3 Rust Heuristic Bots
"""

from __future__ import annotations

import argparse
import math

import numpy as np
import torch

import csmj_core
from csmj_rl.eval_utils import evaluate_vs_heuristic
from csmj_rl.model import ActorNet, load_model_from_checkpoint


def load_actor(ckpt_path: str, device: torch.device, use_ema: bool = False) -> ActorNet:
    model, ckpt = load_model_from_checkpoint(ckpt_path, device)
    if use_ema and ckpt.get("ema_actor") is not None:
        model.actor.load_state_dict(ckpt["ema_actor"])
    model.actor.eval()
    return model.actor


@torch.no_grad()
def run_2v2_match(
    name_a: str,
    actor_a: ActorNet,
    name_b: str,
    actor_b: ActorNet,
    device: torch.device,
    num_games: int = 4000,
    num_envs: int = 256,
    num_threads: int = 16,
    seed: int = 2026_555,
    deterministic: bool = True,
) -> dict[str, float]:
    """2x Model A (opposite seats) vs 2x Model B (opposite seats), rotating parity per env."""
    venv = csmj_core.PyVecEnv(num_envs=num_envs, base_seed=seed, num_threads=num_threads)
    # parity[i] == 0 -> A sits at seats (0, 2), B sits at seats (1, 3); parity == 1 -> swapped
    parity = (np.arange(num_envs, dtype=np.uint8) // 4) % 2
    obs, _, masks, players, _, _, _ = venv.observe()

    a_base_list: list[float] = []
    a_eval_list: list[float] = []
    a_wins = 0
    b_wins = 0
    a_deal_ins = 0
    b_deal_ins = 0
    draws = 0

    def pick(actor: ActorNet, idx: np.ndarray) -> np.ndarray:
        o = torch.from_numpy(obs[idx]).to(device, non_blocking=True)
        m = torch.from_numpy(masks[idx]).to(device, non_blocking=True)
        logits = actor(o).float().masked_fill(~m, -1e9)
        if deterministic:
            return logits.argmax(dim=-1).cpu().numpy()
        return torch.multinomial(torch.softmax(logits, dim=-1), 1).squeeze(-1).cpu().numpy()

    games_done = 0
    while games_done < num_games:
        is_a = (players % 2) == parity
        actions = np.zeros(num_envs, dtype=np.int64)
        idx_a = np.flatnonzero(is_a)
        idx_b = np.flatnonzero(~is_a)
        if idx_a.size > 0:
            actions[idx_a] = pick(actor_a, idx_a)
        if idx_b.size > 0:
            actions[idx_b] = pick(actor_b, idx_b)

        obs, _, masks, players, dones, base_r, eval_r = venv.step(actions)
        if dones.any():
            for i in np.flatnonzero(dones):
                if games_done >= num_games:
                    break
                p = int(parity[i])
                seats_a = (0, 2) if p == 0 else (1, 3)
                seats_b = (1, 3) if p == 0 else (0, 2)
                br4 = base_r[i]
                er4 = eval_r[i]

                # Per-seat average score of Model A in this round (strictly zero-sum vs Model B)
                a_b = 0.5 * (float(br4[seats_a[0]]) + float(br4[seats_a[1]]))
                a_e = 0.5 * (float(er4[seats_a[0]]) + float(er4[seats_a[1]]))
                a_base_list.append(a_b)
                a_eval_list.append(a_e)

                n_pos = int((br4 > 0).sum())
                n_neg = int((br4 < 0).sum())
                if n_pos == 0:
                    draws += 1
                else:
                    if br4[seats_a[0]] > 0 or br4[seats_a[1]] > 0:
                        a_wins += 1
                    if br4[seats_b[0]] > 0 or br4[seats_b[1]] > 0:
                        b_wins += 1
                    if n_neg == 1:
                        if br4[seats_a[0]] < 0 or br4[seats_a[1]] < 0:
                            a_deal_ins += 1
                        else:
                            b_deal_ins += 1

                parity[i] = 1 - parity[i]
                games_done += 1

    arr_b = np.array(a_base_list, dtype=np.float64)
    arr_e = np.array(a_eval_list, dtype=np.float64)
    mean_b = float(arr_b.mean())
    se_b = float(arr_b.std(ddof=1) / math.sqrt(len(arr_b)))
    z_b = mean_b / max(se_b, 1e-9)
    mean_e = float(arr_e.mean())
    se_e = float(arr_e.std(ddof=1) / math.sqrt(len(arr_e)))

    print(f"\n=== 2v2 Cross-Table Arena: {name_a} vs {name_b} ({games_done} games) ===")
    print(f"  {name_a} per-seat Base Score   : {mean_b:+.4f} +/- {se_b:.4f} (z = {z_b:+.2f})")
    print(f"  {name_a} per-seat 2-Bird Score : {mean_e:+.4f} +/- {se_e:.4f}")
    print(
        f"  Team Round Wins : {name_a} {100*a_wins/games_done:.2f}% | "
        f"{name_b} {100*b_wins/games_done:.2f}% | Draw {100*draws/games_done:.2f}%"
    )
    print(
        f"  Team Deal-Ins   : {name_a} {100*a_deal_ins/games_done:.2f}% | "
        f"{name_b} {100*b_deal_ins/games_done:.2f}%"
    )
    return {"mean_base": mean_b, "se_base": se_b, "z_score": z_b, "mean_eval": mean_e}


@torch.no_grad()
def run_1v3_match(
    hero_name: str,
    hero_actor: ActorNet,
    opp_name: str,
    opp_actor: ActorNet,
    device: torch.device,
    num_games: int = 4000,
    num_envs: int = 256,
    num_threads: int = 16,
    seed: int = 2026_777,
) -> dict[str, float]:
    venv = csmj_core.PyVecEnv(num_envs=num_envs, base_seed=seed, num_threads=num_threads)
    hero_seats = ((np.arange(num_envs, dtype=np.uint8) // 4) % 4).copy()
    obs, _, masks, players, _, _, _ = venv.observe()

    base_list: list[float] = []
    eval_list: list[float] = []
    wins = 0
    deal_ins = 0

    def pick(actor: ActorNet, idx: np.ndarray) -> np.ndarray:
        o = torch.from_numpy(obs[idx]).to(device, non_blocking=True)
        m = torch.from_numpy(masks[idx]).to(device, non_blocking=True)
        logits = actor(o).float().masked_fill(~m, -1e9)
        return logits.argmax(dim=-1).cpu().numpy()

    games_done = 0
    while games_done < num_games:
        is_hero = players == hero_seats
        actions = np.zeros(num_envs, dtype=np.int64)
        hi = np.flatnonzero(is_hero)
        oi = np.flatnonzero(~is_hero)
        if hi.size > 0:
            actions[hi] = pick(hero_actor, hi)
        if oi.size > 0:
            actions[oi] = pick(opp_actor, oi)

        obs, _, masks, players, dones, base_r, eval_r = venv.step(actions)
        if dones.any():
            for i in np.flatnonzero(dones):
                if games_done >= num_games:
                    break
                hs = int(hero_seats[i])
                br4 = base_r[i]
                r_h = float(br4[hs])
                base_list.append(r_h)
                eval_list.append(float(eval_r[i, hs]))
                if r_h > 0:
                    wins += 1
                elif r_h < 0 and int((br4 < 0).sum()) == 1:
                    deal_ins += 1
                hero_seats[i] = (hero_seats[i] + 1) % 4
                games_done += 1

    arr_b = np.array(base_list, dtype=np.float64)
    mean_b = float(arr_b.mean())
    se_b = float(arr_b.std(ddof=1) / math.sqrt(len(arr_b)))
    z_b = mean_b / max(se_b, 1e-9)
    mean_e = float(np.mean(eval_list))
    print(
        f"  1v3 Invasion [{hero_name} vs 3x {opp_name}] ({games_done}g): "
        f"base={mean_b:+.4f} +/- {se_b:.4f} (z={z_b:+.2f}) | 2bird={mean_e:+.3f} | "
        f"wr={100*wins/games_done:.2f}% | deal-in={100*deal_ins/games_done:.2f}%"
    )
    return {"mean_base": mean_b, "se_base": se_b, "z_score": z_b}


def main() -> None:
    p = argparse.ArgumentParser(description="Changsha Mahjong Head-to-Head Model Arena")
    p.add_argument("--ckpt-a", type=str, required=True)
    p.add_argument("--name-a", type=str, default="ModelA")
    p.add_argument("--ckpt-b", type=str, required=True)
    p.add_argument("--name-b", type=str, default="ModelB")
    p.add_argument("--games", type=int, default=4000)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    actor_a = load_actor(args.ckpt_a, device)
    actor_b = load_actor(args.ckpt_b, device)

    run_2v2_match(args.name_a, actor_a, args.name_b, actor_b, device, num_games=args.games)
    print("\n=== 1v3 Invasion Tests ===")
    run_1v3_match(args.name_a, actor_a, args.name_b, actor_b, device, num_games=args.games)
    run_1v3_match(args.name_b, actor_b, args.name_a, actor_a, device, num_games=args.games)

    print("\n=== Benchmark vs 3x Rust Heuristic Bot ===")
    ev_a = evaluate_vs_heuristic(actor_a, device, num_games=args.games, num_envs=256, num_threads=16, seed=900_001)
    ev_b = evaluate_vs_heuristic(actor_b, device, num_games=args.games, num_envs=256, num_threads=16, seed=900_001)
    print(f"  {args.name_a} vs 3x Heuristic: base={ev_a['avg_base_score']:+.4f} | 2bird={ev_a['avg_eval_score']:+.3f} | wr={ev_a['win_rate']*100:.2f}%")
    print(f"  {args.name_b} vs 3x Heuristic: base={ev_b['avg_base_score']:+.4f} | 2bird={ev_b['avg_eval_score']:+.3f} | wr={ev_b['win_rate']*100:.2f}%")


if __name__ == "__main__":
    main()
