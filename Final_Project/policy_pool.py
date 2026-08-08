"""Checkpoint and model-pool utilities."""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch

from .config import Config, resolve_path
from .model import Agent


def checkpoint_metadata(path: Path) -> Tuple[int, str]:
    checkpoint = torch.load(Path(path), map_location="cpu")
    return int(checkpoint.get("step", 0)), str(checkpoint.get("stage", "unknown"))


def latest_checkpoint_path(config: Config) -> Path:
    return resolve_path(config.checkpoint_dir) / "latest.pt"


def bc_final_checkpoint_path(config: Config) -> Path:
    return resolve_path(config.checkpoint_dir) / "bc_final.pt"


def save_checkpoint(
    path: Path,
    model: Agent,
    optimizer: torch.optim.Optimizer | None,
    config: Config,
    step: int,
    *,
    stage: str,
    update_latest: bool = True,
    extra: Dict[str, object] | None = None,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict() if optimizer is not None else None,
        "config": config.to_dict(),
        "step": int(step),
        "stage": str(stage),
        "extra": dict(extra) if extra else {},
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    torch.save(payload, path)
    if update_latest and path != latest_checkpoint_path(config):
        shutil.copy2(path, latest_checkpoint_path(config))
    return path


def load_training_state(path: Path) -> Dict[str, object]:
    """Read the persisted PPO scheduler/resume state from a checkpoint (empty if absent)."""
    checkpoint = torch.load(Path(path), map_location="cpu")
    extra = checkpoint.get("extra", {})
    return dict(extra) if isinstance(extra, dict) else {}


def prune_step_checkpoints(config: Config, keep: int, *, prefix: str = "ppo_") -> int:
    """Keep only the most recent ``keep`` per-iteration ``{prefix}*_step_*.pt`` files in the
    checkpoint dir (ranked by step number); delete older ones. ``latest.pt`` and ``bc_final.pt``
    are never touched, and the model pool keeps its own opponent copies, so the deleted step
    files are redundant historical records. ``keep <= 0`` disables pruning. Returns count removed.
    """
    if int(keep) <= 0:
        return 0
    checkpoint_dir = resolve_path(config.checkpoint_dir)
    if not checkpoint_dir.is_dir():
        return 0
    protected = {latest_checkpoint_path(config).name, bc_final_checkpoint_path(config).name}

    def step_of(path: Path) -> int:
        try:
            return int(path.stem.rsplit("_step_", 1)[1])
        except (ValueError, IndexError):
            return -1

    files = sorted(
        (path for path in checkpoint_dir.glob(f"{prefix}*_step_*.pt") if path.name not in protected),
        key=step_of,
    )
    removed = 0
    for path in files[: max(0, len(files) - int(keep))]:
        try:
            path.unlink()
            removed += 1
        except Exception:
            pass
    return removed


def load_checkpoint(
    path: Path,
    model: Agent,
    optimizer: torch.optim.Optimizer | None = None,
    device: torch.device | str = "cpu",
    strict: bool = True,
    load_optimizer: bool = True,
) -> Tuple[int, str]:
    checkpoint = torch.load(Path(path), map_location=device)
    model.load_state_dict(checkpoint["model_state"], strict=strict)
    if load_optimizer and optimizer is not None and checkpoint.get("optimizer_state") is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state"])
    return int(checkpoint.get("step", 0)), str(checkpoint.get("stage", "unknown"))


def model_pool_index_path(config: Config) -> Path:
    return resolve_path(config.model_pool_dir) / "index.jsonl"


def register_checkpoint(
    config: Config,
    checkpoint_path: Path,
    step: int,
    tag: str,
    *,
    diagnostic: bool = False,
) -> Dict[str, object]:
    pool_dir = resolve_path(config.model_pool_dir)
    pool_dir.mkdir(parents=True, exist_ok=True)
    model_id = f"{tag}_step_{int(step):08d}_{time.time_ns()}"
    pool_path = pool_dir / f"{model_id}.pt"
    shutil.copy2(checkpoint_path, pool_path)
    row = {
        "model_id": model_id,
        "checkpoint_path": str(pool_path),
        "step": int(step),
        "tag": str(tag),
        "diagnostic": bool(diagnostic),
        "pool_eligible": not bool(diagnostic),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    with model_pool_index_path(config).open("a", encoding="utf-8") as file:
        file.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    return row


def list_model_pool(config: Config) -> List[Dict[str, object]]:
    index = model_pool_index_path(config)
    if not index.exists():
        return []
    rows = []
    for line in index.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if bool(row.get("diagnostic", False)) or not bool(row.get("pool_eligible", False)):
            continue
        if Path(str(row.get("checkpoint_path", ""))).exists():
            rows.append(row)
    rows.sort(key=lambda item: (int(item.get("step", 0)), str(item.get("model_id", ""))))
    return rows


def latest_model_spec(config: Config) -> Optional[Dict[str, object]]:
    latest = latest_checkpoint_path(config)
    if latest.exists():
        step, stage = checkpoint_metadata(latest)
        return {"model_id": "latest", "checkpoint_path": str(latest), "step": step, "tag": stage}
    bc = bc_final_checkpoint_path(config)
    if bc.exists():
        step, stage = checkpoint_metadata(bc)
        return {"model_id": "bc_final", "checkpoint_path": str(bc), "step": step, "tag": stage}
    pool = list_model_pool(config)
    return pool[-1] if pool else None


def recency_weights(n: int, min_weight: float) -> List[float]:
    """Linear sampling-weight ramp by recency for a pool sorted oldest->newest: the newest
    entry gets weight 1.0 and the oldest gets ``min_weight``. With min_weight > 0 every entry
    stays strictly positive, so no past model is ever excluded; min_weight == 1.0 is uniform."""
    if n <= 1:
        return [1.0] * max(0, int(n))
    m = max(1e-6, float(min_weight))
    return [m + (1.0 - m) * (rank / (n - 1)) for rank in range(int(n))]


def sample_pool(pool: List[Dict[str, object]], config: Config, rng=None) -> Dict[str, object]:
    """Pick one opponent from ``pool`` (sorted oldest->newest). Uniform by default; when
    config.pool_recency_weighting is on, recent checkpoints are favored via recency_weights
    while older ones keep a strictly positive probability."""
    if bool(getattr(config, "pool_recency_weighting", False)) and len(pool) > 1:
        weights = recency_weights(len(pool), getattr(config, "pool_recency_min_weight", 0.2))
        if rng is None:
            import random

            return random.choices(pool, weights=weights, k=1)[0]
        total = float(sum(weights))
        probs = [w / total for w in weights]
        return pool[int(rng.choice(len(pool), p=probs))]
    if rng is None:
        import random

        return random.choice(pool)
    return pool[int(rng.integers(0, len(pool)))]


def historical_model_spec(config: Config, *, allow_latest: bool = True, rng=None) -> Dict[str, object]:
    pool = list_model_pool(config)
    if pool and not allow_latest:
        latest = latest_model_spec(config)
        if latest is not None:
            latest_signature = (int(latest.get("step", 0)), str(latest.get("tag", "")))
            filtered = []
            for row in pool:
                try:
                    row_signature = checkpoint_metadata(Path(str(row["checkpoint_path"])))
                except Exception:
                    row_signature = (int(row.get("step", 0)), str(row.get("tag", "")))
                if row_signature != latest_signature:
                    filtered.append(row)
            pool = filtered
    if pool:
        return sample_pool(pool, config, rng)
    latest = latest_model_spec(config)
    if allow_latest and latest is not None:
        return latest
    raise FileNotFoundError("No model checkpoint is available for model-pool self-play.")
