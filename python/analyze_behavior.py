"""Comprehensive behavioral telemetry for Changsha Mahjong agents.

Measures exact Mahjong tactical metrics over N games:
- Win breakdown: Total Win%, Self-Draw%, Ron (Point-Hu)%, Big-Hu share, Avg Win Score
- Loss breakdown: Deal-In% (放炮率!), Avg Deal-In Loss, Big-Hu Deal-In%, Victim-of-Self-Draw%
- Decision rates when offered: Chi%, Pon%, BuZhang%, KaiGang%, Sea-Draw%, Pass-Hu (主动漏胡!)
- Discard style: % of discards deviating from pure min-shanten (defense / big-hu pivot rate!)
"""

from __future__ import annotations

import argparse
from collections import defaultdict

import numpy as np
import torch

import csmj_core
from csmj_rl.model import ActorNet, load_model_from_checkpoint

ACTION_CHI = (27, 28, 29)
ACTION_PON = 30
ACTION_BU_START, ACTION_BU_END = 31, 58
ACTION_KAI_START, ACTION_KAI_END = 58, 85
ACTION_HU = 85
ACTION_PASS = 86
ACTION_SEA = 87


def load_actor(ckpt_path: str, device: torch.device) -> ActorNet:
    model, _ = load_model_from_checkpoint(ckpt_path, device)
    model.actor.eval()
    return model.actor


@torch.no_grad()
def run_telemetry(
    name: str,
    hero_actor: ActorNet | None,
    opp_actor: ActorNet | None,
    device: torch.device,
    num_games: int = 4000,
    num_envs: int = 256,
    num_threads: int = 16,
    seed: int = 2026888,
) -> dict[str, float]:
    """Run `num_games` measuring seat `hero_seats` (`None` actor means Rust Heuristic Bot)."""
    venv = csmj_core.PyVecEnv(num_envs=num_envs, base_seed=seed, num_threads=num_threads)
    # Balanced (hero_seat, dealer) pairs from round 1: dealer=i%4, hero=(i//4)%4
    hero_seats = ((np.arange(num_envs, dtype=np.uint8) // 4) % 4).copy()
    obs, _, masks, players, _, _, _ = venv.observe()

    stats: dict[str, float] = defaultdict(float)
    games_done = 0

    def infer_actor(actor: ActorNet, idx: np.ndarray) -> np.ndarray:
        o = torch.from_numpy(obs[idx]).to(device, non_blocking=True)
        m = torch.from_numpy(masks[idx]).to(device, non_blocking=True)
        logits = actor(o).float().masked_fill(~m, -1e9)
        return logits.argmax(dim=-1).cpu().numpy()

    while games_done < num_games:
        is_hero = players == hero_seats
        if hero_actor is None or opp_actor is None:
            actions = venv.heuristic_actions()
        else:
            actions = np.zeros(num_envs, dtype=np.int64)

        hero_idx = np.flatnonzero(is_hero)
        opp_idx = np.flatnonzero(~is_hero)

        if hero_actor is not None and hero_idx.size > 0:
            actions[hero_idx] = infer_actor(hero_actor, hero_idx)
        if opp_actor is not None and opp_idx.size > 0:
            actions[opp_idx] = infer_actor(opp_actor, opp_idx)

        # Record Hero tactical decisions BEFORE stepping
        for i in hero_idx:
            m = masks[i]
            a = int(actions[i])
            if int(m.sum()) < 2:
                continue

            # Phase indicators from obs (ch 54=PlayTurn, 55=RespondDiscard, 56=SpecialHu, 57=AskSea)
            is_play_turn = obs[i, 54, 0] > 0.5
            is_resp_discard = obs[i, 55, 0] > 0.5
            is_resp_special = obs[i, 56, 0] > 0.5

            # 1) Hu opportunity & Pass-Hu (主动漏胡)
            if m[ACTION_HU]:
                if is_play_turn:
                    stats["hu_self_opp"] += 1
                    if a != ACTION_HU:
                        stats["pass_hu_self"] += 1
                else:
                    stats["hu_ron_opp"] += 1
                    if a != ACTION_HU:
                        stats["pass_hu_ron"] += 1

            # 2) Chi / Pon opportunities (only count when Hu isn't offered)
            if is_resp_discard and not m[ACTION_HU]:
                if m[27] or m[28] or m[29]:
                    stats["chi_opp"] += 1
                    if a in ACTION_CHI:
                        stats["chi_taken"] += 1
                if m[ACTION_PON]:
                    stats["pon_opp"] += 1
                    if a == ACTION_PON:
                        stats["pon_taken"] += 1

            # 3) BuZhang vs KaiGang opportunities
            has_bu = bool(m[ACTION_BU_START:ACTION_BU_END].any())
            has_kai = bool(m[ACTION_KAI_START:ACTION_KAI_END].any())
            if (has_bu or has_kai) and not m[ACTION_HU]:
                stats["gang_opp"] += 1
                if ACTION_BU_START <= a < ACTION_BU_END:
                    stats["buzhang_taken"] += 1
                elif ACTION_KAI_START <= a < ACTION_KAI_END:
                    stats["kaigang_taken"] += 1
                else:
                    stats["gang_skipped"] += 1

            # 4) Sea draw decision
            if m[ACTION_SEA]:
                stats["sea_opp"] += 1
                if a == ACTION_SEA:
                    stats["sea_taken"] += 1

            # 5) Discard style (PlayTurn discard chosen)
            if is_play_turn and 0 <= a < 27:
                stats["discards"] += 1
                # ch 72 marks tiles achieving minimum overall shanten after discard
                if obs[i, 72, a] > 0.5:
                    stats["disc_min_shanten"] += 1
                else:
                    stats["disc_non_min_shanten"] += 1
                    # Did it instead prioritize Big-Hu route (ch 78)?
                    if obs[i, 78, a] > 0.5:
                        stats["disc_bighu_pivot"] += 1
                # Safety check: was the discarded tile already seen in rivers/melds? (unseen < 3 -> ch 42 == 0)
                if obs[i, 42, a] < 0.5:  # <= 2 unseen copies left (at least 1 visible elsewhere or in hand)
                    stats["disc_seen_safe"] += 1
                # Rank category: 2/5/8 vs 1/9 vs other
                r = a % 9
                if r in (1, 4, 7):
                    stats["disc_258"] += 1
                elif r in (0, 8):
                    stats["disc_19"] += 1

        obs, _, masks, players, dones, base_r, eval_r = venv.step(actions)

        if dones.any():
            for i in np.flatnonzero(dones):
                if games_done >= num_games:
                    break
                hs = int(hero_seats[i])
                br4 = base_r[i]
                er4 = eval_r[i]
                r_hero = float(br4[hs])
                e_hero = float(er4[hs])

                stats["games"] += 1
                stats["sum_base"] += r_hero
                stats["sum_eval"] += e_hero

                n_pos = int((br4 > 0).sum())
                n_neg = int((br4 < 0).sum())

                if n_pos == 0:
                    stats["round_draw"] += 1
                elif r_hero > 0:
                    stats["hero_win"] += 1
                    stats["hero_win_base_sum"] += r_hero
                    if n_neg == 3:
                        # Self-draw win!
                        stats["hero_self_draw"] += 1
                        per_loser = int(round(r_hero / 3.0))
                        if per_loser >= 7:
                            stats["hero_big_hu"] += 1
                            stats["hero_big_hu_stacks"] += per_loser // 7
                        else:
                            stats["hero_ping_hu"] += 1
                    else:
                        # Ron / discard win
                        stats["hero_ron"] += 1
                        pts = int(round(r_hero))
                        if pts >= 7:
                            stats["hero_big_hu"] += 1
                            stats["hero_big_hu_stacks"] += pts // 7
                        else:
                            stats["hero_ping_hu"] += 1
                elif r_hero < 0:
                    stats["hero_lose"] += 1
                    stats["hero_lose_base_sum"] += -r_hero
                    if n_neg == 1:
                        # Hero was the sole payer -> Hero dealt in (放炮)!
                        stats["hero_deal_in"] += 1
                        stats["hero_deal_in_loss_sum"] += -r_hero
                        if -r_hero >= 7:
                            stats["hero_deal_in_bighu"] += 1
                        if n_pos > 1:
                            stats["hero_deal_in_multi"] += 1
                    else:
                        # 3 losers -> someone else self-drew
                        stats["hero_victim_self_draw"] += 1
                else:
                    stats["hero_bystander"] += 1

                games_done += 1
                hero_seats[i] = (hero_seats[i] + 1) % 4

    print_report(name, stats)
    return dict(stats)


def pct(num: float, den: float) -> str:
    return f"{100.0 * num / den:.2f}%" if den > 0 else "N/A"


def avg(num: float, den: float) -> str:
    return f"{num / den:.2f}" if den > 0 else "N/A"


def print_report(name: str, s: dict[str, float]) -> None:
    g = s["games"]
    print(f"\n================ {name} ({int(g)} games) ================")
    print(f"  Avg Base Score : {s['sum_base']/g:+.4f}   | Avg 2-Bird Score : {s['sum_eval']/g:+.4f}")
    print(
        f"  Win Rate       : {pct(s['hero_win'], g)} "
        f"(Self-Draw {pct(s['hero_self_draw'], g)}, Ron {pct(s['hero_ron'], g)})"
    )
    print(
        f"  Win Composition: PingHu {pct(s['hero_ping_hu'], s['hero_win'])}, "
        f"BigHu {pct(s['hero_big_hu'], s['hero_win'])} "
        f"(Avg Win Base = +{avg(s['hero_win_base_sum'], s['hero_win'])})"
    )
    print(
        f"  Loss Breakdown : Deal-In(放炮) {pct(s['hero_deal_in'], g)} "
        f"(Avg Deal-In Loss = -{avg(s['hero_deal_in_loss_sum'], s['hero_deal_in'])}, "
        f"BigHu Deal-In {pct(s['hero_deal_in_bighu'], s['hero_deal_in'])}) | "
        f"Opponent Self-Draw {pct(s['hero_victim_self_draw'], g)}"
    )
    print(
        f"  Round Draw(荒庄): {pct(s['round_draw'], g)} | Bystander(0分) {pct(s['hero_bystander'], g)}"
    )
    print(
        f"  Melding Rates  : Chi {pct(s['chi_taken'], s['chi_opp'])} ({int(s['chi_taken'])}/{int(s['chi_opp'])}) | "
        f"Pon {pct(s['pon_taken'], s['pon_opp'])} ({int(s['pon_taken'])}/{int(s['pon_opp'])})"
    )
    print(
        f"  Gang Choices   : BuZhang {pct(s['buzhang_taken'], s['gang_opp'])} | "
        f"KaiGang {pct(s['kaigang_taken'], s['gang_opp'])} | "
        f"Skip {pct(s['gang_skipped'], s['gang_opp'])} (total opps={int(s['gang_opp'])})"
    )
    print(
        f"  Pass-Hu (漏胡) : Ron Pass {pct(s['pass_hu_ron'], s['hu_ron_opp'])} "
        f"({int(s['pass_hu_ron'])}/{int(s['hu_ron_opp'])}) | "
        f"Self-Draw Pass {pct(s['pass_hu_self'], s['hu_self_opp'])} "
        f"({int(s['pass_hu_self'])}/{int(s['hu_self_opp'])})"
    )
    print(
        f"  Sea Draw (海底): {pct(s['sea_taken'], s['sea_opp'])} ({int(s['sea_taken'])}/{int(s['sea_opp'])})"
    )
    print(
        f"  Discard Style  : Min-Shanten {pct(s['disc_min_shanten'], s['discards'])} | "
        f"Non-Min {pct(s['disc_non_min_shanten'], s['discards'])} "
        f"(of which BigHu-Pivot {pct(s['disc_bighu_pivot'], s['disc_non_min_shanten'])}) | "
        f"258-Disc {pct(s['disc_258'], s['discards'])}, 1/9-Disc {pct(s['disc_19'], s['discards'])}"
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--bc-ckpt", type=str, default="/root/changsha-mahjong/runs/bc_routeA/bc_latest.pt")
    p.add_argument("--rl-ckpt", type=str, default="/root/changsha-mahjong/runs/ppo_routeA_v1/rl_best.pt")
    p.add_argument("--games", type=int, default=4000)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bc_actor = load_actor(args.bc_ckpt, device)
    rl_actor = load_actor(args.rl_ckpt, device)

    run_telemetry("1) Heuristic Bot vs 3 Heuristic (Baseline)", None, None, device, num_games=args.games)
    run_telemetry("2) RouteA BC vs 3 Heuristic", bc_actor, None, device, num_games=args.games)
    run_telemetry("3) RouteA RL_BEST vs 3 Heuristic", rl_actor, None, device, num_games=args.games)
    run_telemetry("4) 4x RouteA RL_BEST (Pure AI Self-Play)", rl_actor, rl_actor, device, num_games=args.games)


if __name__ == "__main__":
    main()
