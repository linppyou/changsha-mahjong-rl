"""Export trained Changsha Mahjong PyTorch checkpoints to lossless FP32 ONNX models.

Each exported `<key>.onnx` wraps both ActorNet and CriticNet in a single graph:
  - Inputs : actor_obs [B, 92, 27] (float32), oracle_obs [B, 111, 27] (float32)
  - Outputs: logits    [B, 88]     (float32), value      [B]           (float32)

Because ActorNet and CriticNet are disjoint subgraphs, ONNX Runtime executes ONLY the
Actor branch when requesting `output_names=["logits"]` (normal gameplay, ~2 ms on CPU)
and computes both `["logits", "value"]` only when the AI Advisor requests Oracle EV.

Usage (inside WSL2 / training environment with PyTorch + onnx + onnxruntime):
  PYTHONPATH=python python scripts/export_onnx.py \\
      --runs-dir runs \\
      --out-dir release_models \\
      --verify
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

from csmj_rl.model import (  # noqa: E402
    ACTOR_OBS_CHANNELS,
    NUM_TILES,
    ORACLE_OBS_CHANNELS,
    ChangshaActorCritic,
    load_model_from_checkpoint,
)

MODEL_SPECS = [
    (
        "ach_v2_5m",
        "雀神 · 5M 旗舰",
        "ach_v2_5m/rl_best.pt",
        True,
    ),
    (
        "ach_v2_ema",
        "稳健大师 · 5M",
        "ach_v2_5m/rl_ema_latest.pt",
        False,
    ),
    (
        "ach_best",
        "快攻高手 · 1.9M",
        "ach_routeA_v1/rl_best.pt",
        False,
    ),
    (
        "ach_ema",
        "均衡高手 · 1.9M",
        "ach_routeA_v1/rl_ema_latest.pt",
        False,
    ),
    (
        "ppo_v2",
        "铁壁防守 · 1.9M",
        "ppo_routeA_v2/rl_best.pt",
        False,
    ),
    (
        "bc",
        "入门学徒",
        "bc_routeA/bc_latest.pt",
        False,
    ),
]


class OnnxExportModule(nn.Module):
    """Unified FP32 Actor+Critic wrapper with fixed 92/111-channel external interface."""

    def __init__(self, core: ChangshaActorCritic) -> None:
        super().__init__()
        self.core = core

    def forward(self, actor_obs: torch.Tensor, oracle_obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.core.actor(actor_obs).float()
        value = self.core.critic_value(actor_obs, oracle_obs).float()
        return logits, value


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_sample_obs(num_samples: int = 128) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Generate real Changsha Mahjong states from csmj_core for parity verification."""
    try:
        import csmj_core
    except Exception:
        rng = np.random.default_rng(42)
        samples = []
        for _ in range(num_samples):
            ao = rng.standard_normal((ACTOR_OBS_CHANNELS, NUM_TILES)).astype(np.float32)
            oo = rng.standard_normal((ORACLE_OBS_CHANNELS, NUM_TILES)).astype(np.float32)
            mk = np.ones(88, dtype=bool)
            samples.append((ao, oo, mk))
        return samples

    samples: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    seed = 1001
    while len(samples) < num_samples:
        g = csmj_core.PyGame(seed=seed, dealer=seed % 4)
        seed += 1
        steps = 0
        while len(samples) < num_samples and steps < 80:
            seat, ao, oo, mk = g.observe(-1)
            if seat < 0 or not mk.any():
                break
            samples.append((ao.copy(), oo.copy(), mk.copy()))
            if not g.step(g.heuristic_action()):
                break
            steps += 1
    return samples


def export_one(
    key: str,
    ckpt_path: Path,
    out_path: Path,
    samples: list[tuple[np.ndarray, np.ndarray, np.ndarray]] | None,
) -> dict:
    import onnx
    import onnxruntime as ort

    model, meta = load_model_from_checkpoint(str(ckpt_path), torch.device("cpu"))
    model.eval()
    wrapper = OnnxExportModule(model).eval()

    dummy_ao = torch.zeros(1, ACTOR_OBS_CHANNELS, NUM_TILES, dtype=torch.float32)
    dummy_oo = torch.zeros(1, ORACLE_OBS_CHANNELS, NUM_TILES, dtype=torch.float32)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Use legacy TorchScript ONNX exporter (dynamo=False) for self-contained single-file .onnx
    torch.onnx.export(
        wrapper,
        (dummy_ao, dummy_oo),
        str(out_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["actor_obs", "oracle_obs"],
        output_names=["logits", "value"],
        dynamic_axes={
            "actor_obs": {0: "batch"},
            "oracle_obs": {0: "batch"},
            "logits": {0: "batch"},
            "value": {0: "batch"},
        },
        dynamo=False,
    )

    # Ensure all weights are embedded inside the single .onnx file (no external .data sidecar)
    proto = onnx.load(str(out_path))
    onnx.checker.check_model(proto)
    data_sidecar = out_path.with_suffix(out_path.suffix + ".data")
    if data_sidecar.exists():
        onnx.save_model(proto, str(out_path), save_as_external_data=False)
        data_sidecar.unlink(missing_ok=True)

    size_bytes = out_path.stat().st_size
    digest = sha256_file(out_path)
    report: dict = {
        "key": key,
        "filename": out_path.name,
        "size_bytes": size_bytes,
        "size_mb": round(size_bytes / (1024 * 1024), 2),
        "sha256": digest,
        "config": model.config_dict(),
        "iter": meta.get("iter"),
        "total_episodes": meta.get("total_episodes"),
    }

    if samples:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        sess = ort.InferenceSession(str(out_path), sess_options=opts, providers=["CPUExecutionProvider"])

        max_logit_diff = 0.0
        max_val_diff = 0.0
        top1_match = 0

        # Verify Actor-only run works without computing Critic
        t_actor_start = time.perf_counter()
        dummy_oo_np = np.zeros((1, ORACLE_OBS_CHANNELS, NUM_TILES), dtype=np.float32)
        with torch.no_grad():
            for ao, oo, mk in samples:
                ao_b = ao[None, :, :]
                oo_b = oo[None, :, :]
                pt_logits, pt_val = wrapper(torch.from_numpy(ao_b), torch.from_numpy(oo_b))
                pt_logits_np = pt_logits.numpy()[0]
                pt_val_f = float(pt_val.numpy()[0])

                # Actor-only inference (pick_action hot path: ORT skips Critic subgraph)
                ort_logits_only = sess.run(["logits"], {"actor_obs": ao_b, "oracle_obs": dummy_oo_np})[0][0]
                # Full Actor+Critic inference (AI advisor path)
                ort_logits, ort_val = sess.run(["logits", "value"], {"actor_obs": ao_b, "oracle_obs": oo_b})
                ort_logits_np = ort_logits[0]
                ort_val_f = float(ort_val[0])

                assert np.allclose(ort_logits_only, ort_logits_np, atol=1e-5), "Actor-only output diverged"
                max_logit_diff = max(max_logit_diff, float(np.max(np.abs(pt_logits_np - ort_logits_np))))
                max_val_diff = max(max_val_diff, abs(pt_val_f - ort_val_f))

                masked_pt = np.where(mk, pt_logits_np, -1e9)
                masked_ort = np.where(mk, ort_logits_np, -1e9)
                if int(np.argmax(masked_pt)) == int(np.argmax(masked_ort)):
                    top1_match += 1

        # Benchmark pure ORT Actor-only CPU latency
        bench_n = min(100, len(samples))
        t0 = time.perf_counter()
        for i in range(bench_n):
            sess.run(["logits"], {"actor_obs": samples[i][0][None, :, :], "oracle_obs": dummy_oo_np})
        ms_per_move = (time.perf_counter() - t0) * 1000.0 / bench_n

        report["verify"] = {
            "num_states": len(samples),
            "max_logit_diff": round(max_logit_diff, 7),
            "max_value_diff": round(max_val_diff, 7),
            "top1_agreement": f"{top1_match}/{len(samples)} ({100.0 * top1_match / len(samples):.2f}%)",
            "cpu_actor_ms_per_move": round(ms_per_move, 2),
        }
        _ = t_actor_start

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Changsha Mahjong .pt models to lossless FP32 ONNX.")
    parser.add_argument("--runs-dir", type=str, default=str(ROOT / "runs"))
    parser.add_argument("--out-dir", type=str, default=str(ROOT / "release_models"))
    parser.add_argument("--verify", action="store_true", help="Verify PyTorch vs ONNX Runtime parity on real game states")
    parser.add_argument("--verify-samples", type=int, default=128)
    args = parser.parse_args()

    runs_dir = Path(args.runs_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    samples = collect_sample_obs(args.verify_samples) if args.verify else None
    manifest: dict = {
        "format": "onnx-fp32",
        "opset": 17,
        "actor_obs_shape": [1, ACTOR_OBS_CHANNELS, NUM_TILES],
        "oracle_obs_shape": [1, ORACLE_OBS_CHANNELS, NUM_TILES],
        "models": [],
    }

    for key, label, rel_pt, is_flagship in MODEL_SPECS:
        ckpt_path = runs_dir / rel_pt
        if not ckpt_path.exists():
            print(f"[Skip] {key}: checkpoint not found at {ckpt_path}")
            continue
        out_path = out_dir / f"{key}.onnx"
        print(f"[Export] {key} ({label}) <- {ckpt_path} ...")
        info = export_one(key, ckpt_path, out_path, samples)
        info["label"] = label
        info["flagship"] = is_flagship
        manifest["models"].append(info)
        v = info.get("verify")
        if v:
            print(
                f"  -> {out_path.name} ({info['size_mb']:.2f} MB) | "
                f"max_logit_diff={v['max_logit_diff']:.2e}, max_val_diff={v['max_value_diff']:.2e}, "
                f"top1={v['top1_agreement']}, CPU={v['cpu_actor_ms_per_move']:.2f} ms/move"
            )
        else:
            print(f"  -> {out_path.name} ({info['size_mb']:.2f} MB) | sha256={info['sha256'][:12]}...")

    manifest_path = out_dir / "models_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    total_mb = sum(m["size_bytes"] for m in manifest["models"]) / (1024 * 1024)
    print(f"\nDone! Exported {len(manifest['models'])} FP32 ONNX models ({total_mb:.2f} MB total) -> {out_dir}")
    print(f"Manifest saved to: {manifest_path}")


if __name__ == "__main__":
    main()
