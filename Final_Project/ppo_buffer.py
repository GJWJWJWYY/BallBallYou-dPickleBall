"""Rollout dataset and PPO target materialization."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from .config import Config, resolve_path
from .preprocess import load_or_create_mask_codes, stack_window
from .rewards import compute_gae, compute_shape_reward_pair, perspective_score_reward, perspective_shape_reward


ROLLOUT_DTYPE = np.dtype(
    [
        ("frame", np.uint8, (51, 131, 3)),
        ("action_left", np.int16, (3,)),
        ("action_right", np.int16, (3,)),
        ("reward", np.int8, (2,)),
        ("done", np.bool_),
        ("episode_start", np.bool_),
        ("train_left", np.bool_),
        ("train_right", np.bool_),
        ("old_logprob", np.float32, (2,)),
        ("old_score_value", np.float32, (2,)),
        ("old_shape_value", np.float32, (2,)),
    ]
)


@dataclass(frozen=True)
class RolloutSample:
    sample_id: int
    file_id: int
    t: int
    side_id: int


class RolloutFile:
    def __init__(self, path: Path, config: Config) -> None:
        self.path = Path(path)
        self.data = np.load(self.path, mmap_mode="r", allow_pickle=False)
        names = set(self.data.dtype.names or [])
        required = {
            "frame",
            "action_left",
            "action_right",
            "reward",
            "done",
            "train_left",
            "train_right",
            "old_logprob",
            "old_score_value",
            "old_shape_value",
        }
        if not required.issubset(names):
            raise ValueError(f"Rollout file is missing {required - names}: {self.path}")
        self.length = int(len(self.data))
        self.mask_codes = load_or_create_mask_codes(self.path, config, self.data["frame"])
        self.reward_pair = np.asarray(self.data["reward"], dtype=np.float32)
        self.done = np.asarray(self.data["done"], dtype=bool)
        if "episode_start" in names:
            self.episode_start = np.asarray(self.data["episode_start"], dtype=bool).copy()
        else:
            self.episode_start = np.zeros(self.length, dtype=bool)
        if self.length:
            self.episode_start[0] = True
            self.episode_start[1:] |= self.done[:-1]
        self.shape_pair = compute_shape_reward_pair(self.mask_codes, self.reward_pair, self.done, config)

    def train_mask(self, side_id: int) -> np.ndarray:
        return np.asarray(self.data["train_left" if int(side_id) == 0 else "train_right"], dtype=bool)

    def action(self, t: int, side_id: int) -> np.ndarray:
        field = "action_left" if int(side_id) == 0 else "action_right"
        return np.asarray(self.data[field][t], dtype=np.int64)

    def obs_stack(self, t: int, stack_size: int, side_id: int) -> np.ndarray:
        return stack_window(self.mask_codes, t, stack_size, side_id, episode_start=self.episode_start)


def discover_rollout_files(config: Config, paths: Sequence[str | Path] | None = None) -> List[Path]:
    roots = [resolve_path(config.rollout_dir)] if paths is None else [resolve_path(path) for path in paths]
    files: List[Path] = []
    for root in roots:
        if root.is_file() and root.suffix == ".npy":
            files.append(root)
        elif root.is_dir():
            files.extend(sorted(root.rglob("*.npy")))
    return sorted(path for path in set(files) if "incomplete" not in path.name)


def discover_latest_rollout_files(config: Config) -> List[Path]:
    """Return complete rollout files from the latest explicit/collected run only."""
    root = resolve_path(config.rollout_dir)
    if root.is_file():
        return discover_rollout_files(config, [root])
    if root.is_dir() and root.name.startswith("collect_"):
        files = discover_rollout_files(config, [root])
        if files:
            return files
        raise FileNotFoundError(f"No complete PPO rollout .npy files found under explicit run dir {root}")
    if not root.exists():
        raise FileNotFoundError(f"Rollout dir does not exist: {root}")

    candidates: List[Tuple[int, str, Path, List[Path]]] = []
    for child in root.iterdir():
        if not child.is_dir() or not child.name.startswith("collect_"):
            continue
        files = discover_rollout_files(config, [child])
        if files:
            candidates.append((child.stat().st_mtime_ns, child.name, child, files))
    if not candidates:
        raise FileNotFoundError(f"No complete collect_* rollout runs found under {root}")
    _mtime, _name, latest_dir, files = max(candidates, key=lambda item: (item[0], item[1]))
    print(f"[ppo-buffer] using latest rollout run {latest_dir}", flush=True)
    return files


class PPORolloutDataset(Dataset):
    def __init__(self, config: Config, files: Sequence[Path] | None = None) -> None:
        self.config = config
        paths = list(files) if files is not None else discover_rollout_files(config)
        if not paths:
            raise FileNotFoundError(f"No PPO rollout .npy files found under {resolve_path(config.rollout_dir)}")
        self.files = [RolloutFile(path, config) for path in paths]
        self.samples: List[RolloutSample] = []
        old_logprob: List[float] = []
        old_score_value: List[float] = []
        old_shape_value: List[float] = []
        score_adv: List[float] = []
        shape_adv: List[float] = []
        score_return: List[float] = []
        shape_return: List[float] = []

        for file_id, rollout_file in enumerate(self.files):
            score_event = np.abs(rollout_file.reward_pair).sum(axis=-1) > 0
            for side_id in (0, 1):
                train_mask = rollout_file.train_mask(side_id)
                if not bool(train_mask.any()):
                    continue
                score_rewards = perspective_score_reward(rollout_file.reward_pair, side_id)
                shape_rewards = perspective_shape_reward(rollout_file.shape_pair, side_id)
                # Dense shape rewards mean "reward is nonzero" no longer marks an episode
                # boundary; both streams reset only at score/done so GAE bootstraps the rally.
                score_dones = score_event | rollout_file.done
                shape_dones = score_event | rollout_file.done
                old_score = np.asarray(rollout_file.data["old_score_value"][:, side_id], dtype=np.float32)
                old_shape = np.asarray(rollout_file.data["old_shape_value"][:, side_id], dtype=np.float32)
                s_adv, s_ret = compute_gae(
                    score_rewards,
                    old_score,
                    score_dones,
                    config.score_gamma,
                    config.score_gae_lambda,
                )
                h_adv, h_ret = compute_gae(
                    shape_rewards,
                    old_shape,
                    shape_dones,
                    config.shape_gamma,
                    config.shape_gae_lambda,
                )
                for t in range(rollout_file.length):
                    if not bool(train_mask[t]):
                        continue
                    sample_id = len(self.samples)
                    self.samples.append(RolloutSample(sample_id, file_id, t, side_id))
                    old_logprob.append(float(rollout_file.data["old_logprob"][t, side_id]))
                    old_score_value.append(float(old_score[t]))
                    old_shape_value.append(float(old_shape[t]))
                    score_adv.append(float(s_adv[t]))
                    shape_adv.append(float(h_adv[t]))
                    score_return.append(float(s_ret[t]))
                    shape_return.append(float(h_ret[t]))
        if not self.samples:
            raise ValueError("Rollout files contained no trainable samples.")
        self.old_logprob = np.asarray(old_logprob, dtype=np.float32)
        self.old_score_value = np.asarray(old_score_value, dtype=np.float32)
        self.old_shape_value = np.asarray(old_shape_value, dtype=np.float32)
        self.score_adv = np.asarray(score_adv, dtype=np.float32)
        self.shape_adv = np.asarray(shape_adv, dtype=np.float32)
        self.score_return = np.asarray(score_return, dtype=np.float32)
        self.shape_return = np.asarray(shape_return, dtype=np.float32)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        sample = self.samples[int(index)]
        rollout_file = self.files[sample.file_id]
        obs = rollout_file.obs_stack(sample.t, self.config.stack_size, sample.side_id)
        action = rollout_file.action(sample.t, sample.side_id)
        sid = sample.sample_id
        return {
            "obs": torch.from_numpy(obs).float(),
            "action": torch.from_numpy(action.astype(np.int64)).long(),
            "old_logprob": torch.tensor(float(self.old_logprob[sid]), dtype=torch.float32),
            "old_score_value": torch.tensor(float(self.old_score_value[sid]), dtype=torch.float32),
            "old_shape_value": torch.tensor(float(self.old_shape_value[sid]), dtype=torch.float32),
            "score_adv": torch.tensor(float(self.score_adv[sid]), dtype=torch.float32),
            "shape_adv": torch.tensor(float(self.shape_adv[sid]), dtype=torch.float32),
            "score_return": torch.tensor(float(self.score_return[sid]), dtype=torch.float32),
            "shape_return": torch.tensor(float(self.shape_return[sid]), dtype=torch.float32),
        }

    @torch.no_grad()
    def materialize_from_model(
        self,
        agent: torch.nn.Module,
        device: torch.device,
        batch_size: int = 256,
    ) -> Dict[str, float]:
        """Refresh old logprobs, values, advantages, and returns from current model.

        This mirrors the materialization step used by the previous PPO code and
        makes repeated optimization iterations over a stored rollout explicitly
        recompute their value baseline. For freshly collected rollouts this should
        match the behavior policy, because the collector used the latest model.
        """
        agent.eval()
        full_outputs: Dict[Tuple[int, int], Dict[str, np.ndarray]] = {}
        for file_id, rollout_file in enumerate(self.files):
            score_event = np.abs(rollout_file.reward_pair).sum(axis=-1) > 0
            for side_id in (0, 1):
                if not bool(rollout_file.train_mask(side_id).any()):
                    continue
                logprobs = np.zeros(rollout_file.length, dtype=np.float32)
                score_values = np.zeros(rollout_file.length, dtype=np.float32)
                shape_values = np.zeros(rollout_file.length, dtype=np.float32)
                for start in range(0, rollout_file.length, int(batch_size)):
                    end = min(start + int(batch_size), rollout_file.length)
                    obs = np.stack(
                        [rollout_file.obs_stack(t, self.config.stack_size, side_id) for t in range(start, end)],
                        axis=0,
                    )
                    actions = np.stack([rollout_file.action(t, side_id) for t in range(start, end)], axis=0)
                    obs_t = torch.from_numpy(obs).to(device=device, dtype=torch.float32)
                    act_t = torch.from_numpy(actions).to(device=device, dtype=torch.long)
                    _action, logprob, _entropy, score_value, shape_value = agent.get_action_and_value(
                        obs_t,
                        action=act_t,
                    )
                    logprobs[start:end] = logprob.detach().cpu().numpy()
                    score_values[start:end] = score_value.detach().cpu().numpy()
                    shape_values[start:end] = shape_value.detach().cpu().numpy()
                score_rewards = perspective_score_reward(rollout_file.reward_pair, side_id)
                shape_rewards = perspective_shape_reward(rollout_file.shape_pair, side_id)
                score_dones = score_event | rollout_file.done
                shape_dones = score_event | rollout_file.done
                score_adv, score_ret = compute_gae(
                    score_rewards,
                    score_values,
                    score_dones,
                    self.config.score_gamma,
                    self.config.score_gae_lambda,
                )
                shape_adv, shape_ret = compute_gae(
                    shape_rewards,
                    shape_values,
                    shape_dones,
                    self.config.shape_gamma,
                    self.config.shape_gae_lambda,
                )
                full_outputs[(file_id, side_id)] = {
                    "logprob": logprobs,
                    "score_value": score_values,
                    "shape_value": shape_values,
                    "score_adv": score_adv,
                    "shape_adv": shape_adv,
                    "score_return": score_ret,
                    "shape_return": shape_ret,
                }

        for sample in self.samples:
            values = full_outputs[(sample.file_id, sample.side_id)]
            sid = sample.sample_id
            t = sample.t
            self.old_logprob[sid] = values["logprob"][t]
            self.old_score_value[sid] = values["score_value"][t]
            self.old_shape_value[sid] = values["shape_value"][t]
            self.score_adv[sid] = values["score_adv"][t]
            self.shape_adv[sid] = values["shape_adv"][t]
            self.score_return[sid] = values["score_return"][t]
            self.shape_return[sid] = values["shape_return"][t]
        combined = self.score_adv + self.shape_adv
        return {
            "samples": float(len(self.samples)),
            "old_logprob_mean": float(self.old_logprob.mean()) if len(self.old_logprob) else 0.0,
            "score_adv_std": float(self.score_adv.std()) if len(self.score_adv) else 0.0,
            "shape_adv_std": float(self.shape_adv.std()) if len(self.shape_adv) else 0.0,
            "combined_adv_std": float(combined.std()) if len(combined) else 0.0,
        }


def create_fake_rollout(config: Config, length: int = 128) -> Path:
    output = resolve_path(config.rollout_dir) / "fake" / f"fake_rollout_v2_{length}.npy"
    output.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(config.seed)
    data = np.empty(length, dtype=ROLLOUT_DTYPE)
    data["frame"] = rng.integers(0, 255, size=(length, 51, 131, 3), dtype=np.uint8)
    data["action_left"] = rng.integers(0, 3, size=(length, 3), dtype=np.int16)
    data["action_right"] = rng.integers(0, 3, size=(length, 3), dtype=np.int16)
    data["reward"] = 0
    data["done"] = False
    data["episode_start"] = False
    data["episode_start"][0] = True
    data["train_left"] = True
    data["train_right"] = True
    data["old_logprob"] = np.float32(-3.0 * np.log(3.0))
    data["old_score_value"] = 0.0
    data["old_shape_value"] = 0.0
    for t in range(31, length, 32):
        side = (t // 32) % 2
        data["reward"][t, side] = 1
        data["done"][t] = True
        if t + 1 < length:
            data["episode_start"][t + 1] = True
    np.save(output, data)
    return output
