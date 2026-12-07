"""Phase 3: CTDE-PPO / CTDE-ACH (Actor-Critic Hedge) Self-Play RL for Changsha Mahjong.

Supports two policy optimization algorithms sharing the exact same Rust VecEnv + Oracle Critic GAE:
- `--algo ppo`: Standard Clipped Surrogate PPO with cosine LR & linear entropy annealing.
- `--algo ach`: Actor-Critic Hedge (inspired by Tencent LuckyJ / ICLR 2022 & Magnetic Mirror Descent):
    1) Legal-action zero-mean logit centering
    2) Soft logit magnitude cap (|z| <= ach_logit_cap) preventing permanent exploration collapse
    3) Magnetic KL anchor toward Polyak-averaged EMA equilibrium policy (suppressing 4-player cycling)
    4) Tracks and evaluates both last-iterate actor and EMA average actor.
"""

from __future__ import annotations

import argparse
import copy
import csv
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import csmj_core
from csmj_rl.eval_utils import evaluate_vs_heuristic
from csmj_rl.model import ActorNet, ChangshaActorCritic


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CTDE-PPO / CTDE-ACH Self-Play for Changsha Mahjong")
    p.add_argument("--algo", type=str, default="ppo", choices=["ppo", "ach"])
    p.add_argument("--save-dir", type=str, default="runs/ppo_oracle_v1")
    p.add_argument("--init-ckpt", type=str, default="", help="Optional BC or RL checkpoint to initialize from")
    p.add_argument("--no-oracle", action="store_true", help="Ablation: use standard 80-ch Critic instead of 99-ch Oracle Critic")

    # Parallel environments
    p.add_argument("--sp-envs", type=int, default=512, help="Pure self-play / historical-pool envs")
    p.add_argument("--anchor-envs", type=int, default=16, help="1-hero vs 3-heuristic anchor envs (0 to disable)")
    p.add_argument("--hist-frac", type=float, default=0.25, help="Fraction of sp-envs playing against a historical checkpoint")
    p.add_argument("--num-threads", type=int, default=16)

    # Shared PPO/ACH hyperparameters
    p.add_argument("--iters", type=int, default=200)
    p.add_argument("--target-samples", type=int, default=65536, help="Completed decision samples per update")
    p.add_argument("--ppo-epochs", type=int, default=3)
    p.add_argument("--minibatch-size", type=int, default=2048)
    p.add_argument("--lr-actor", type=float, default=8e-5)
    p.add_argument("--lr-critic", type=float, default=2e-4)
    p.add_argument("--clip-eps", type=float, default=0.15)
    p.add_argument("--ent-coef", type=float, default=0.010)
    p.add_argument("--ent-coef-end", type=float, default=0.002)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--reward-scale", type=float, default=1.0 / 7.0)
    p.add_argument("--critic-warmup-iters", type=int, default=5, help="Freeze actor for first K iters when resuming from BC")

    # ACH-specific hyperparameters
    p.add_argument("--ach-logit-cap", type=float, default=6.0, help="Soft magnitude cap on centered legal logits")
    p.add_argument("--ach-cap-coef", type=float, default=0.02, help="Quadratic penalty weight for logits exceeding cap")
    p.add_argument("--ach-kl-coef", type=float, default=0.03, help="Magnetic KL weight toward EMA reference policy")
    p.add_argument("--ema-tau", type=float, default=0.05, help="Polyak EMA rate for ACH average policy")

    # Architecture
    p.add_argument("--d-model", type=int, default=192)
    p.add_argument("--nhead", type=int, default=6)
    p.add_argument("--num-layers", type=int, default=4)

    # Pool & Evaluation
    p.add_argument("--snapshot-every", type=int, default=15)
    p.add_argument("--max-pool-size", type=int, default=16)
    p.add_argument("--eval-every", type=int, default=20)
    p.add_argument("--eval-games", type=int, default=800)
    p.add_argument("--seed", type=int, default=100)
    p.add_argument("--compile", action="store_true", help="Enable torch.compile")
    return p.parse_args()


def center_legal_logits(raw_logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Zero-mean center raw logits strictly over legal actions (invariant for softmax, stabilizes ACH)."""
    mask_f = mask.to(raw_logits.dtype)
    n_legal = mask_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
    mean_l = (raw_logits * mask_f).sum(dim=-1, keepdim=True) / n_legal
    return torch.where(mask, raw_logits - mean_l, torch.zeros_like(raw_logits))


@torch.no_grad()
def update_ema(ema_net: torch.nn.Module, src_net: torch.nn.Module, tau: float) -> None:
    for p_ema, p_src in zip(ema_net.parameters(), src_net.parameters()):
        p_ema.data.mul_(1.0 - tau).add_(p_src.data, alpha=tau)


class TrajectoryCollector:
    """Stores per-(env, seat) trajectories and flushes exact GAE when episodes finish."""

    def __init__(self, num_envs: int, gamma: float, gae_lambda: float, reward_scale: float) -> None:
        self.num_envs = num_envs
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.reward_scale = reward_scale
        self.pending: list[list[list[tuple]]] = [[[] for _ in range(4)] for _ in range(num_envs)]

    def record(
        self,
        env_idx: int,
        seat: int,
        actor_obs: np.ndarray,
        oracle_obs: np.ndarray,
        mask: np.ndarray,
        action: int,
        logp: float,
        value: float,
    ) -> None:
        if int(mask.sum()) < 2:
            return
        self.pending[env_idx][seat].append(
            (actor_obs.copy(), oracle_obs.copy(), mask.copy(), action, logp, value)
        )

    def finish_env(
        self,
        env_idx: int,
        base_rewards_4: np.ndarray,
        train_seats: tuple[int, ...] | list[int],
        out_lists: dict[str, list],
    ) -> int:
        added = 0
        for seat in range(4):
            traj = self.pending[env_idx][seat]
            if traj and seat in train_seats:
                r_final = float(base_rewards_4[seat]) * self.reward_scale
                T = len(traj)
                advs = np.zeros(T, dtype=np.float32)
                rets = np.zeros(T, dtype=np.float32)
                next_v = 0.0
                gae = 0.0
                for t in range(T - 1, -1, -1):
                    val_t = traj[t][5]
                    rew_t = r_final if t == T - 1 else 0.0
                    delta = rew_t + self.gamma * next_v - val_t
                    gae = delta + self.gamma * self.gae_lambda * gae
                    advs[t] = gae
                    rets[t] = gae + val_t
                    next_v = val_t
                for t in range(T):
                    a_obs, o_obs, msk, act, lp, val = traj[t]
                    out_lists["actor_obs"].append(a_obs)
                    out_lists["oracle_obs"].append(o_obs)
                    out_lists["masks"].append(msk)
                    out_lists["actions"].append(act)
                    out_lists["logps"].append(lp)
                    out_lists["values"].append(val)
                    out_lists["advs"].append(float(advs[t]))
                    out_lists["rets"].append(float(rets[t]))
                added += T
            traj.clear()
        return added


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    csv_path = save_dir / "rl_metrics.csv"

    use_oracle = not args.no_oracle
    is_ach = args.algo == "ach"

    model = ChangshaActorCritic(
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.num_layers,
        use_oracle_critic=use_oracle,
    ).to(device)

    if args.init_ckpt:
        ckpt = torch.load(args.init_ckpt, map_location=device, weights_only=False)
        sd = ckpt["model"]
        model_sd = model.state_dict()
        loaded_keys = 0
        for k, v in sd.items():
            if k in model_sd and model_sd[k].shape == v.shape:
                model_sd[k] = v
                loaded_keys += 1
        model.load_state_dict(model_sd)
        print(f"[{args.algo.upper()}] Loaded {loaded_keys}/{len(model_sd)} tensors from {args.init_ckpt}")

    # EMA average policy network (used by ACH for magnetic KL anchor + equilibrium evaluation)
    ema_actor = copy.deepcopy(model.actor).to(device)
    ema_actor.eval()
    for p in ema_actor.parameters():
        p.requires_grad_(False)

    actor_fwd = torch.compile(model.actor) if (args.compile and device.type == "cuda") else model.actor
    critic_fwd = torch.compile(model.critic) if (args.compile and device.type == "cuda") else model.critic
    ema_fwd = torch.compile(ema_actor) if (args.compile and device.type == "cuda" and is_ach) else ema_actor

    opt_actor = torch.optim.AdamW(model.actor.parameters(), lr=args.lr_actor, eps=1e-5, weight_decay=1e-4)
    opt_critic = torch.optim.AdamW(model.critic.parameters(), lr=args.lr_critic, eps=1e-5, weight_decay=1e-4)
    sched_actor = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt_actor, T_max=max(1, args.iters - args.critic_warmup_iters), eta_min=args.lr_actor * 0.2
    )
    sched_critic = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt_critic, T_max=args.iters, eta_min=args.lr_critic * 0.2
    )

    # Historical opponent pool (CPU state dicts of ActorNet)
    opponent_pool: list[dict] = [copy.deepcopy(model.actor.state_dict())]
    opp_actor = ActorNet(d_model=args.d_model, nhead=args.nhead, num_layers=args.num_layers).to(device)
    opp_actor.eval()

    # Environments (strictly balanced dealer vs hero seat rotation)
    sp_venv = csmj_core.PyVecEnv(num_envs=args.sp_envs, base_seed=args.seed, num_threads=args.num_threads)
    sp_obs, sp_oracle, sp_masks, sp_players, _, _, _ = sp_venv.observe()
    sp_collector = TrajectoryCollector(args.sp_envs, args.gamma, args.gae_lambda, args.reward_scale)

    n_hist_envs = int(args.sp_envs * args.hist_frac)
    sp_pure_count = args.sp_envs - n_hist_envs
    hist_hero_seats = ((np.arange(args.sp_envs, dtype=np.uint8) // 4) % 4).copy()

    has_anchor = args.anchor_envs > 0
    if has_anchor:
        an_venv = csmj_core.PyVecEnv(
            num_envs=args.anchor_envs,
            base_seed=args.seed + 500_000,
            num_threads=max(2, args.num_threads // 2),
        )
        an_obs, an_oracle, an_masks, an_players, _, _, _ = an_venv.observe()
        an_collector = TrajectoryCollector(args.anchor_envs, args.gamma, args.gae_lambda, args.reward_scale)
        an_hero_seats = ((np.arange(args.anchor_envs, dtype=np.uint8) // 4) % 4).copy()

    print(
        f"[{args.algo.upper()}] Device={device} (amp={amp_dtype}) | OracleCritic={use_oracle} | "
        f"sp_envs={args.sp_envs} (pure={sp_pure_count}, hist={n_hist_envs}) + anchor_envs={args.anchor_envs}"
    )
    if is_ach:
        print(
            f"[ACH] logit_cap={args.ach_logit_cap}, cap_coef={args.ach_cap_coef}, "
            f"kl_ema_coef={args.ach_kl_coef}, ema_tau={args.ema_tau}"
        )

    with open(csv_path, "w", newline="") as f:
        csv.writer(f).writerow([
            "iter", "total_episodes", "total_samples", "pi_loss", "vf_loss",
            "entropy", "approx_kl", "clip_frac", "kl_ema", "cap_loss",
            "ev_critic", "sps", "eval_base", "eval_2bird", "eval_wr", "eval_ema_base",
        ])

    total_samples = 0
    total_episodes = 0
    best_eval_base = -1e9
    t_start = time.time()

    for it in range(1, args.iters + 1):
        t_iter = time.time()
        opp_actor.load_state_dict(random.choice(opponent_pool))
        opp_actor.eval()

        batch_lists: dict[str, list] = {
            "actor_obs": [], "oracle_obs": [], "masks": [],
            "actions": [], "logps": [], "values": [], "advs": [], "rets": [],
        }
        collected = 0
        iter_episodes = 0

        model.eval()
        with torch.no_grad():
            while collected < args.target_samples:
                is_hero_sp = np.ones(args.sp_envs, dtype=bool)
                if n_hist_envs > 0:
                    is_hero_sp[sp_pure_count:] = sp_players[sp_pure_count:] == hist_hero_seats[sp_pure_count:]

                sp_actions = np.zeros(args.sp_envs, dtype=np.int64)
                sp_logps = np.zeros(args.sp_envs, dtype=np.float32)
                sp_vals = np.zeros(args.sp_envs, dtype=np.float32)

                hero_idx = np.flatnonzero(is_hero_sp)
                if hero_idx.size > 0:
                    ao = torch.from_numpy(sp_obs[hero_idx]).to(device, non_blocking=True)
                    oo = torch.from_numpy(sp_oracle[hero_idx]).to(device, non_blocking=True)
                    mk = torch.from_numpy(sp_masks[hero_idx]).to(device, non_blocking=True)
                    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
                        raw_logits = actor_fwd(ao).float()
                        c_in = oo if use_oracle else ao
                        vals = critic_fwd(c_in).float()
                    logits = raw_logits.masked_fill(~mk, -1e9)
                    log_probs = F.log_softmax(logits, dim=-1)
                    probs = log_probs.exp()
                    acts = torch.multinomial(probs, num_samples=1).squeeze(-1)
                    lps = log_probs.gather(-1, acts.unsqueeze(-1)).squeeze(-1)

                    sp_actions[hero_idx] = acts.cpu().numpy()
                    sp_logps[hero_idx] = lps.cpu().numpy()
                    sp_vals[hero_idx] = vals.cpu().numpy()

                    for i in hero_idx:
                        sp_collector.record(
                            int(i), int(sp_players[i]),
                            sp_obs[i], sp_oracle[i], sp_masks[i],
                            int(sp_actions[i]), float(sp_logps[i]), float(sp_vals[i]),
                        )

                opp_idx = np.flatnonzero(~is_hero_sp)
                if opp_idx.size > 0:
                    ao = torch.from_numpy(sp_obs[opp_idx]).to(device, non_blocking=True)
                    mk = torch.from_numpy(sp_masks[opp_idx]).to(device, non_blocking=True)
                    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
                        logits = opp_actor(ao).float().masked_fill(~mk, -1e9)
                    probs = F.softmax(logits, dim=-1)
                    acts = torch.multinomial(probs, num_samples=1).squeeze(-1)
                    sp_actions[opp_idx] = acts.cpu().numpy()

                sp_obs, sp_oracle, sp_masks, sp_players, sp_dones, sp_base_r, _ = sp_venv.step(sp_actions)

                if sp_dones.any():
                    for i in np.flatnonzero(sp_dones):
                        i_int = int(i)
                        train_seats = (0, 1, 2, 3) if i_int < sp_pure_count else (int(hist_hero_seats[i_int]),)
                        collected += sp_collector.finish_env(i_int, sp_base_r[i_int], train_seats, batch_lists)
                        if i_int >= sp_pure_count:
                            hist_hero_seats[i_int] = (hist_hero_seats[i_int] + 1) % 4
                        iter_episodes += 1

                if has_anchor:
                    an_actions = an_venv.heuristic_actions()
                    hero_an = np.flatnonzero(an_players == an_hero_seats)
                    if hero_an.size > 0:
                        ao = torch.from_numpy(an_obs[hero_an]).to(device, non_blocking=True)
                        oo = torch.from_numpy(an_oracle[hero_an]).to(device, non_blocking=True)
                        mk = torch.from_numpy(an_masks[hero_an]).to(device, non_blocking=True)
                        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
                            logits = actor_fwd(ao).float().masked_fill(~mk, -1e9)
                            c_in = oo if use_oracle else ao
                            vals = critic_fwd(c_in).float()
                        log_probs = F.log_softmax(logits, dim=-1)
                        probs = log_probs.exp()
                        acts = torch.multinomial(probs, num_samples=1).squeeze(-1)
                        lps = log_probs.gather(-1, acts.unsqueeze(-1)).squeeze(-1)

                        acts_np = acts.cpu().numpy()
                        lps_np = lps.cpu().numpy()
                        vals_np = vals.cpu().numpy()
                        an_actions[hero_an] = acts_np

                        for k, env_i in enumerate(hero_an):
                            ei = int(env_i)
                            an_collector.record(
                                ei, int(an_players[ei]),
                                an_obs[ei], an_oracle[ei], an_masks[ei],
                                int(acts_np[k]), float(lps_np[k]), float(vals_np[k]),
                            )

                    an_obs, an_oracle, an_masks, an_players, an_dones, an_base_r, _ = an_venv.step(an_actions)
                    if an_dones.any():
                        for i in np.flatnonzero(an_dones):
                            i_int = int(i)
                            collected += an_collector.finish_env(
                                i_int, an_base_r[i_int], (int(an_hero_seats[i_int]),), batch_lists
                            )
                            an_hero_seats[i_int] = (an_hero_seats[i_int] + 1) % 4
                            iter_episodes += 1

        total_samples += collected
        total_episodes += iter_episodes

        b_actor_obs = torch.from_numpy(np.stack(batch_lists["actor_obs"], axis=0)).to(device, non_blocking=True)
        b_oracle_obs = torch.from_numpy(np.stack(batch_lists["oracle_obs"], axis=0)).to(device, non_blocking=True)
        b_masks = torch.from_numpy(np.stack(batch_lists["masks"], axis=0)).to(device, non_blocking=True)
        b_actions = torch.tensor(batch_lists["actions"], dtype=torch.long, device=device)
        b_old_logp = torch.tensor(batch_lists["logps"], dtype=torch.float32, device=device)
        b_old_vals = torch.tensor(batch_lists["values"], dtype=torch.float32, device=device)
        b_advs = torch.tensor(batch_lists["advs"], dtype=torch.float32, device=device)
        b_rets = torch.tensor(batch_lists["rets"], dtype=torch.float32, device=device)

        var_y = torch.var(b_rets)
        ev_critic = float(1.0 - torch.var(b_rets - b_old_vals) / (var_y + 1e-8))
        b_advs = (b_advs - b_advs.mean()) / (b_advs.std() + 1e-8)

        # Precompute EMA reference log-probs once per batch if ACH
        b_ref_logp = None
        if is_ach:
            ref_chunks = []
            with torch.no_grad():
                for start in range(0, collected, args.minibatch_size * 2):
                    ao_c = b_actor_obs[start : start + args.minibatch_size * 2]
                    mk_c = b_masks[start : start + args.minibatch_size * 2]
                    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
                        ref_raw = ema_fwd(ao_c).float()
                    ref_c = center_legal_logits(ref_raw, mk_c).masked_fill(~mk_c, -1e9)
                    ref_chunks.append(F.log_softmax(ref_c, dim=-1))
            b_ref_logp = torch.cat(ref_chunks, dim=0)

        model.train()
        freeze_actor = bool(args.init_ckpt) and (it <= args.critic_warmup_iters)
        frac = (it - 1) / max(1, args.iters - 1)
        cur_ent_coef = args.ent_coef + frac * (args.ent_coef_end - args.ent_coef)

        pi_loss_sum = 0.0
        vf_loss_sum = 0.0
        ent_sum = 0.0
        kl_sum = 0.0
        clip_sum = 0.0
        kl_ema_sum = 0.0
        cap_loss_sum = 0.0
        n_mb = 0

        for _ in range(args.ppo_epochs):
            perm = torch.randperm(collected, device=device)
            for start in range(0, collected, args.minibatch_size):
                idx = perm[start : start + args.minibatch_size]
                ao = b_actor_obs[idx]
                oo = b_oracle_obs[idx]
                mk = b_masks[idx]
                act = b_actions[idx]
                old_lp = b_old_logp[idx]
                adv = b_advs[idx]
                ret = b_rets[idx]

                # Critic update
                opt_critic.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
                    c_in = oo if use_oracle else ao
                    new_v = critic_fwd(c_in).float()
                    vf_loss = F.mse_loss(new_v, ret)
                (args.vf_coef * vf_loss).backward()
                torch.nn.utils.clip_grad_norm_(model.critic.parameters(), 1.0)
                opt_critic.step()

                # Actor update
                if not freeze_actor:
                    opt_actor.zero_grad(set_to_none=True)
                    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
                        raw_logits = actor_fwd(ao).float()
                        if is_ach:
                            centered = center_legal_logits(raw_logits, mk)
                            logits = centered.masked_fill(~mk, -1e9)
                        else:
                            centered = None
                            logits = raw_logits.masked_fill(~mk, -1e9)

                        log_probs = F.log_softmax(logits, dim=-1)
                        probs = log_probs.exp()
                        new_lp = log_probs.gather(-1, act.unsqueeze(-1)).squeeze(-1)
                        safe_lp = torch.where(mk, log_probs, torch.zeros_like(log_probs))
                        entropy = -(probs * safe_lp).sum(dim=-1).mean()

                        log_ratio = new_lp - old_lp
                        ratio = log_ratio.exp()
                        surr1 = ratio * adv
                        surr2 = torch.clamp(ratio, 1.0 - args.clip_eps, 1.0 + args.clip_eps) * adv
                        pi_loss = -torch.min(surr1, surr2).mean()

                        actor_total = pi_loss - cur_ent_coef * entropy

                        kl_ema_val = 0.0
                        cap_val = 0.0
                        if is_ach and centered is not None and b_ref_logp is not None:
                            ref_lp = b_ref_logp[idx]
                            safe_ref_lp = torch.where(mk, ref_lp, torch.zeros_like(ref_lp))
                            kl_ema = (probs * (safe_lp - safe_ref_lp)).sum(dim=-1).mean()

                            n_legal = mk.float().sum(dim=-1).clamp(min=1.0)
                            excess = F.relu(centered.abs() - args.ach_logit_cap) * mk.float()
                            cap_loss = (excess.pow(2).sum(dim=-1) / n_legal).mean()

                            actor_total = (
                                actor_total
                                + args.ach_kl_coef * kl_ema
                                + args.ach_cap_coef * cap_loss
                            )
                            kl_ema_val = float(kl_ema.item())
                            cap_val = float(cap_loss.item())

                    actor_total.backward()
                    torch.nn.utils.clip_grad_norm_(model.actor.parameters(), 0.5)
                    opt_actor.step()

                    with torch.no_grad():
                        approx_kl = float(((ratio - 1.0) - log_ratio).mean().item())
                        clip_frac = float(((ratio - 1.0).abs() > args.clip_eps).float().mean().item())
                    pi_loss_sum += float(pi_loss.item())
                    ent_sum += float(entropy.item())
                    kl_sum += approx_kl
                    clip_sum += clip_frac
                    kl_ema_sum += kl_ema_val
                    cap_loss_sum += cap_val

                vf_loss_sum += float(vf_loss.item())
                n_mb += 1

        sched_critic.step()
        if not freeze_actor:
            sched_actor.step()
            if is_ach:
                update_ema(ema_actor, model.actor, args.ema_tau)

        sps = collected / max(time.time() - t_iter, 1e-6)
        avg_pi = pi_loss_sum / max(n_mb, 1)
        avg_vf = vf_loss_sum / max(n_mb, 1)
        avg_ent = ent_sum / max(n_mb, 1)
        avg_kl = kl_sum / max(n_mb, 1)
        avg_clip = clip_sum / max(n_mb, 1)
        avg_kl_ema = kl_ema_sum / max(n_mb, 1)
        avg_cap = cap_loss_sum / max(n_mb, 1)

        if it % args.snapshot_every == 0:
            snap_src = ema_actor if is_ach else model.actor
            opponent_pool.append(copy.deepcopy(snap_src.state_dict()))
            if len(opponent_pool) > args.max_pool_size:
                opponent_pool.pop(1)

        eval_base_s = ""
        eval_2b_s = ""
        eval_wr_s = ""
        eval_ema_s = ""
        if it % args.eval_every == 0 or it == args.iters or it == 1:
            ev = evaluate_vs_heuristic(
                model.actor,
                device=device,
                num_games=args.eval_games,
                num_envs=128,
                num_threads=args.num_threads,
                seed=800_000 + it,
                deterministic=True,
            )
            eval_base_s = f"{ev['avg_base_score']:+.3f}"
            eval_2b_s = f"{ev['avg_eval_score']:+.2f}"
            eval_wr_s = f"{ev['win_rate']*100:.1f}%"

            ema_msg = ""
            best_candidate_score = ev["avg_base_score"]
            best_is_ema = False
            if is_ach:
                ev_ema = evaluate_vs_heuristic(
                    ema_actor,
                    device=device,
                    num_games=args.eval_games,
                    num_envs=128,
                    num_threads=args.num_threads,
                    seed=800_000 + it,
                    deterministic=True,
                )
                eval_ema_s = f"{ev_ema['avg_base_score']:+.3f}"
                ema_msg = f" | ema_base={eval_ema_s} ema_wr={ev_ema['win_rate']*100:.1f}%"
                if ev_ema["avg_base_score"] > best_candidate_score:
                    best_candidate_score = ev_ema["avg_base_score"]
                    best_is_ema = True

            tag = " [WARMUP]" if freeze_actor else ""
            ach_diag = f" kl_ema={avg_kl_ema:.4f} cap={avg_cap:.4f}" if is_ach else ""
            print(
                f"[{args.algo.upper()} it={it:4d}/{args.iters}{tag}] eps={total_episodes:,} samp={total_samples:,} | "
                f"vf={avg_vf:.4f} ev={ev_critic:.3f} ent={avg_ent:.3f} kl={avg_kl:.4f}{ach_diag} | "
                f"{sps:,.0f} samp/s | vs Heur: base={eval_base_s} 2bird={eval_2b_s} wr={eval_wr_s}{ema_msg} "
                f"({time.time()-t_start:.0f}s)",
                flush=True,
            )
            ckpt = {
                "algo": args.algo,
                "model": model.state_dict(),
                "ema_actor": ema_actor.state_dict() if is_ach else None,
                "config": model.config_dict(),
                "iter": it,
                "total_episodes": total_episodes,
                "total_samples": total_samples,
                "eval": ev,
            }
            torch.save(ckpt, save_dir / "rl_latest.pt")
            if is_ach:
                ema_ckpt = copy.deepcopy(ckpt)
                ema_model_sd = copy.deepcopy(model.state_dict())
                for k, v in ema_actor.state_dict().items():
                    ema_model_sd[f"actor.{k}"] = v
                ema_ckpt["model"] = ema_model_sd
                torch.save(ema_ckpt, save_dir / "rl_ema_latest.pt")

            if best_candidate_score > best_eval_base:
                best_eval_base = best_candidate_score
                if best_is_ema and is_ach:
                    torch.save(ema_ckpt, save_dir / "rl_best.pt")
                else:
                    torch.save(ckpt, save_dir / "rl_best.pt")
        elif it % 5 == 0:
            tag = " [WARMUP]" if freeze_actor else ""
            ach_diag = f" kl_ema={avg_kl_ema:.4f} cap={avg_cap:.4f}" if is_ach else ""
            print(
                f"[{args.algo.upper()} it={it:4d}/{args.iters}{tag}] eps={total_episodes:,} | "
                f"vf={avg_vf:.4f} ev={ev_critic:.3f} ent={avg_ent:.3f} kl={avg_kl:.4f} clip={avg_clip:.3f}{ach_diag} | "
                f"{sps:,.0f} samp/s",
                flush=True,
            )

        with open(csv_path, "a", newline="") as f:
            csv.writer(f).writerow([
                it, total_episodes, total_samples, f"{avg_pi:.5f}", f"{avg_vf:.5f}",
                f"{avg_ent:.4f}", f"{avg_kl:.5f}", f"{avg_clip:.4f}", f"{avg_kl_ema:.5f}",
                f"{avg_cap:.5f}", f"{ev_critic:.4f}", f"{sps:.1f}",
                eval_base_s, eval_2b_s, eval_wr_s, eval_ema_s,
            ])

    print(
        f"[{args.algo.upper()}] Done! Best vs-Heuristic avg_base_score={best_eval_base:+.3f}, "
        f"saved to {save_dir / 'rl_best.pt'}"
    )


if __name__ == "__main__":
    main()
