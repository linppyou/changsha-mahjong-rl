"""Download pre-trained Changsha Mahjong FP32 ONNX models from GitHub Releases.

Zero third-party dependencies (Python standard library only).
Supports optional mirror prefix for faster downloads in Mainland China.

Examples:
  # Download flagship 5M model only (~39 MB)
  python scripts/download_models.py --models flagship

  # Download all 6 models (~138 MB)
  python scripts/download_models.py --models all

  # Download via GitHub mirror proxy
  python scripts/download_models.py --models all --mirror https://gh-proxy.com/
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_REPO = "wmjjkk/changsha-mahjong-rl"
DEFAULT_TAG = "v1.0-models"

ALL_MODEL_KEYS = (
    "ach_v2_5m",
    "ach_v2_ema",
    "ach_best",
    "ach_ema",
    "ppo_v2",
    "bc",
)

MODEL_LABELS = {
    "ach_v2_5m": "雀神 · 5M 旗舰",
    "ach_v2_ema": "稳健大师 · 5M",
    "ach_best": "快攻高手 · 1.9M",
    "ach_ema": "均衡高手 · 1.9M",
    "ppo_v2": "铁壁防守 · 1.9M",
    "bc": "入门学徒",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_release_url(repo: str, tag: str, filename: str, mirror: str = "") -> str:
    raw = f"https://github.com/{repo}/releases/download/{tag}/{filename}"
    m = mirror.strip()
    if not m:
        return raw
    if not m.endswith("/"):
        m += "/"
    return m + raw


def download_file(url: str, dest: Path, expected_sha256: str | None = None, timeout: float = 30.0) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "csmj-model-downloader/1.0"})

    print(f"[Download] {dest.name} <- {url}")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        with open(tmp, "wb") as f:
            while True:
                chunk = resp.read(256 * 1024)
                if not chunk:
                    break
                f.write(chunk)
                done += len(chunk)
                if total > 0:
                    pct = 100.0 * done / total
                    sys.stdout.write(f"\r  {done / 1048576:6.2f} / {total / 1048576:6.2f} MB ({pct:5.1f}%)")
                    sys.stdout.flush()
    if total > 0:
        sys.stdout.write("\n")

    if expected_sha256:
        actual = sha256_file(tmp)
        if actual.lower() != expected_sha256.lower():
            tmp.unlink(missing_ok=True)
            raise RuntimeError(
                f"SHA-256 mismatch for {dest.name}: expected {expected_sha256[:12]}, got {actual[:12]}"
            )
    os.replace(tmp, dest)


def fetch_manifest(repo: str, tag: str, mirror: str = "") -> dict[str, dict]:
    url = build_release_url(repo, tag, "models_manifest.json", mirror=mirror)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "csmj-model-downloader/1.0"})
        with urllib.request.urlopen(req, timeout=15.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return {m["key"]: m for m in data.get("models", []) if "key" in m}
    except Exception:
        return {}


def resolve_keys(spec: str) -> list[str]:
    s = (spec or "all").strip().lower()
    if s == "all":
        return list(ALL_MODEL_KEYS)
    if s == "flagship":
        return ["ach_v2_5m"]
    keys = [k.strip() for k in s.split(",") if k.strip()]
    invalid = [k for k in keys if k not in ALL_MODEL_KEYS]
    if invalid:
        raise ValueError(f"Unknown model key(s): {invalid}. Valid: {list(ALL_MODEL_KEYS)}")
    return keys


def ensure_models(
    out_dir: Path,
    keys: list[str],
    repo: str = DEFAULT_REPO,
    tag: str = DEFAULT_TAG,
    mirror: str = "",
    force: bool = False,
) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    missing = [k for k in keys if force or not (out_dir / f"{k}.onnx").exists()]
    if not missing:
        return [out_dir / f"{k}.onnx" for k in keys]

    manifest = fetch_manifest(repo, tag, mirror=mirror)
    downloaded: list[Path] = []
    for k in missing:
        fname = f"{k}.onnx"
        dest = out_dir / fname
        expected_sha = manifest.get(k, {}).get("sha256")
        url = build_release_url(repo, tag, fname, mirror=mirror)
        try:
            download_file(url, dest, expected_sha256=expected_sha)
            print(f"[OK] {k} ({MODEL_LABELS.get(k, k)}) -> {dest}")
            downloaded.append(dest)
        except urllib.error.HTTPError as exc:
            print(f"[Error] HTTP {exc.code} downloading {fname} from {url}", file=sys.stderr)
            raise
        except Exception as exc:
            print(f"[Error] Failed downloading {fname}: {exc}", file=sys.stderr)
            raise
    return downloaded


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Download Changsha Mahjong FP32 ONNX models from GitHub Release.")
    parser.add_argument("--models", type=str, default="all", help="'all', 'flagship', or comma-separated keys")
    parser.add_argument("--out-dir", type=str, default=str(root / "models"))
    parser.add_argument("--repo", type=str, default=os.environ.get("CSMJ_MODEL_REPO", DEFAULT_REPO))
    parser.add_argument("--tag", type=str, default=os.environ.get("CSMJ_MODEL_TAG", DEFAULT_TAG))
    parser.add_argument("--mirror", type=str, default=os.environ.get("CSMJ_GH_MIRROR", ""), help="Optional GitHub mirror prefix, e.g. https://gh-proxy.com/")
    parser.add_argument("--force", action="store_true", help="Re-download even if local .onnx already exists")
    args = parser.parse_args()

    keys = resolve_keys(args.models)
    out_dir = Path(args.out_dir)
    ensure_models(out_dir=out_dir, keys=keys, repo=args.repo, tag=args.tag, mirror=args.mirror, force=args.force)
    print(f"\nAll requested models ready in: {out_dir}")


if __name__ == "__main__":
    main()
