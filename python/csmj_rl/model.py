"""27-Token Transformer Actor + Privileged Oracle Critic (CTDE) for Changsha Mahjong."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

NUM_TILES = 27
NUM_ACTIONS = 88
ACTOR_OBS_CHANNELS = 92
ORACLE_OBS_CHANNELS = 111

# Action index mapping matching csmj_core/src/tile.rs:
#   0..27  : Discard(t)
#   27..31 : ChiLeft(27), ChiMid(28), ChiRight(29), Pon(30)
#   31..58 : BuZhang(t)
#   58..85 : KaiGang(t)
#   85..88 : Hu(85), Pass(86), DrawSea(87)
GLOBAL_ACTION_INDICES = (27, 28, 29, 30, 85, 86, 87)


class TileTransformerEncoder(nn.Module):
    """Encodes [B, C, 27] spatial mahjong tensors as 27 contextualized tile tokens."""

    def __init__(
        self,
        in_channels: int,
        d_model: int = 192,
        nhead: int = 6,
        num_layers: int = 4,
        ff_mult: int = 4,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(in_channels, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        # Learnable identity embedding for each of the 27 tiles (1m..9m, 1p..9p, 1s..9s)
        self.tile_pos_emb = nn.Parameter(torch.randn(1, NUM_TILES, d_model) * 0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * ff_mult,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            enable_nested_tensor=False,
        )
        self.final_norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, 27] -> [B, 27, C]
        h = x.transpose(1, 2)
        h = self.input_proj(h) + self.tile_pos_emb
        h = self.encoder(h)
        return self.final_norm(h)  # [B, 27, d_model]


class ActorNet(nn.Module):
    """Legal imperfect-information policy network with tile-aligned action heads."""

    def __init__(
        self,
        in_channels: int = ACTOR_OBS_CHANNELS,
        d_model: int = 192,
        nhead: int = 6,
        num_layers: int = 4,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.backbone = TileTransformerEncoder(
            in_channels=in_channels,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
        )
        # Per-tile head outputs 3 logits per tile token: [Discard(t), BuZhang(t), KaiGang(t)]
        self.tile_action_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 3),
        )
        # Global head outputs 7 logits: [ChiLeft, ChiMid, ChiRight, Pon, Hu, Pass, DrawSea]
        self.global_action_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, len(GLOBAL_ACTION_INDICES)),
        )

    def forward(self, actor_obs: torch.Tensor) -> torch.Tensor:
        if actor_obs.shape[1] > self.in_channels:
            actor_obs = actor_obs[:, : self.in_channels, :]
        h = self.backbone(actor_obs)  # [B, 27, D]
        tile_logits = self.tile_action_head(h)  # [B, 27, 3]
        discard_logits = tile_logits[:, :, 0]  # [B, 27]
        buzhang_logits = tile_logits[:, :, 1]  # [B, 27]
        kaigang_logits = tile_logits[:, :, 2]  # [B, 27]

        pooled = torch.cat([h.mean(dim=1), h.amax(dim=1)], dim=-1)  # [B, 2*D]
        g_logits = self.global_action_head(pooled)  # [B, 7]

        # Assemble exact 88-dim logits:
        # [0..27: Discard] [27..31: ChiL, ChiM, ChiR, Pon] [31..58: BuZhang] [58..85: KaiGang] [85..88: Hu, Pass, DrawSea]
        return torch.cat(
            [
                discard_logits,
                g_logits[:, :4],
                buzhang_logits,
                kaigang_logits,
                g_logits[:, 4:],
            ],
            dim=-1,
        )


class CriticNet(nn.Module):
    """Value network supporting either privileged Oracle obs (81 ch) or standard Actor obs (62 ch)."""

    def __init__(
        self,
        in_channels: int = ORACLE_OBS_CHANNELS,
        d_model: int = 192,
        nhead: int = 6,
        num_layers: int = 4,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.backbone = TileTransformerEncoder(
            in_channels=in_channels,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
        )
        self.value_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )

    def forward(self, critic_obs: torch.Tensor) -> torch.Tensor:
        if critic_obs.shape[1] > self.in_channels:
            # Preserve both leading actor channels and trailing 19 oracle-extra channels for older ckpts
            extra = 19
            if self.in_channels > extra and critic_obs.shape[1] > extra:
                act_ch = self.in_channels - extra
                critic_obs = torch.cat([critic_obs[:, :act_ch, :], critic_obs[:, -extra:, :]], dim=1)
            else:
                critic_obs = critic_obs[:, : self.in_channels, :]
        h = self.backbone(critic_obs)
        pooled = torch.cat([h.mean(dim=1), h.amax(dim=1)], dim=-1)
        return self.value_head(pooled).squeeze(-1)  # [B]


class ChangshaActorCritic(nn.Module):
    """Decoupled CTDE Actor-Critic wrapper."""

    def __init__(
        self,
        d_model: int = 192,
        nhead: int = 6,
        num_layers: int = 4,
        use_oracle_critic: bool = True,
        actor_in_channels: int = ACTOR_OBS_CHANNELS,
        critic_in_channels: int | None = None,
    ) -> None:
        super().__init__()
        self.use_oracle_critic = use_oracle_critic
        self.d_model = d_model
        self.nhead = nhead
        self.num_layers = num_layers
        self.actor_in_channels = actor_in_channels
        if critic_in_channels is None:
            critic_in_channels = (actor_in_channels + 19) if use_oracle_critic else actor_in_channels
        self.critic_in_channels = critic_in_channels
        self.actor = ActorNet(
            in_channels=actor_in_channels,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
        )
        self.critic = CriticNet(
            in_channels=critic_in_channels,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
        )

    def actor_logits(self, actor_obs: torch.Tensor, action_mask: torch.Tensor) -> torch.Tensor:
        logits = self.actor(actor_obs).float()
        return logits.masked_fill(~action_mask, -1e9)

    def critic_value(self, actor_obs: torch.Tensor, oracle_obs: torch.Tensor) -> torch.Tensor:
        inp = oracle_obs if self.use_oracle_critic else actor_obs
        return self.critic(inp).float()

    @torch.no_grad()
    def act(
        self,
        actor_obs: torch.Tensor,
        oracle_obs: torch.Tensor,
        action_mask: torch.Tensor,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = self.actor_logits(actor_obs, action_mask)
        log_probs = F.log_softmax(logits, dim=-1)
        if deterministic:
            actions = logits.argmax(dim=-1)
        else:
            probs = log_probs.exp()
            actions = torch.multinomial(probs, num_samples=1).squeeze(-1)
        chosen_logp = log_probs.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
        values = self.critic_value(actor_obs, oracle_obs)
        return actions, chosen_logp, values

    def evaluate_actions(
        self,
        actor_obs: torch.Tensor,
        oracle_obs: torch.Tensor,
        action_mask: torch.Tensor,
        actions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = self.actor_logits(actor_obs, action_mask)
        log_probs = F.log_softmax(logits, dim=-1)
        probs = log_probs.exp()
        chosen_logp = log_probs.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
        # Entropy computed strictly over legal actions to avoid 0 * (-1e9) numerical issues
        safe_logp = torch.where(action_mask, log_probs, torch.zeros_like(log_probs))
        entropy = -(probs * safe_logp).sum(dim=-1)
        values = self.critic_value(actor_obs, oracle_obs)
        return chosen_logp, entropy, values

    def config_dict(self) -> dict:
        return {
            "d_model": self.d_model,
            "nhead": self.nhead,
            "num_layers": self.num_layers,
            "use_oracle_critic": self.use_oracle_critic,
            "actor_in_channels": self.actor_in_channels,
            "critic_in_channels": self.critic_in_channels,
        }


def load_model_from_checkpoint(ckpt_path: str, device: torch.device) -> tuple[ChangshaActorCritic, dict]:
    """Auto-detect architecture & channel dimensions from any V1 (80-ch) or V2 (92-ch) checkpoint."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    sd = ckpt["model"]
    cfg = ckpt.get("config", {})
    actor_in = cfg.get("actor_in_channels") or int(sd["actor.backbone.input_proj.0.weight"].shape[1])
    critic_in = cfg.get("critic_in_channels") or int(sd["critic.backbone.input_proj.0.weight"].shape[1])
    model = ChangshaActorCritic(
        d_model=cfg.get("d_model", 192),
        nhead=cfg.get("nhead", 6),
        num_layers=cfg.get("num_layers", 4),
        use_oracle_critic=cfg.get("use_oracle_critic", critic_in > actor_in),
        actor_in_channels=actor_in,
        critic_in_channels=critic_in,
    ).to(device)
    model.load_state_dict(sd)
    return model, ckpt
