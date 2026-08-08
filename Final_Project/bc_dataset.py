"""Behavior cloning dataset from human-generated structured .npy files."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from .config import Config, resolve_path
from .preprocess import action_to_canonical, load_or_create_mask_codes, stack_window
from .rewards import (
    compute_shape_reward_pair,
    discounted_return_and_mask,
    perspective_score_reward,
    perspective_shape_reward,
    rally_winner_mask,
)


@dataclass(frozen=True)
class BCSample:
    file_id: int
    t: int
    side_id: int


class HumanFile:
    def __init__(self, path: Path, config: Config) -> None:
        self.path = Path(path)
        self.config = config
        self.data = np.load(self.path, mmap_mode="r", allow_pickle=False)
        names = set(self.data.dtype.names or [])
        required = {"frame", "action_left", "action_right", "reward"}
        if not required.issubset(names):
            raise ValueError(f"Human data file is missing {required}: {self.path}")
        self.length = int(len(self.data))
        self.mask_codes = load_or_create_mask_codes(self.path, config, self.data["frame"])
        self.reward_pair = np.asarray(self.data["reward"], dtype=np.float32)
        score_event = np.abs(self.reward_pair).sum(axis=-1) > 0
        done_event = np.asarray(self.data["done"], dtype=bool) if "done" in names else np.zeros(self.length, dtype=bool)
        boundary_event = score_event | done_event
        # Frame-stack resets only at the match boundary (each human file is one 21-point match,
        # so that is the file start / any explicit done), NOT at every point. The obs stack
        # therefore stays continuous across scores within a match. boundary_event (score|done)
        # is still used below for value-target credit and rally winners.
        self.episode_start = np.zeros(self.length, dtype=bool)
        if self.length:
            self.episode_start[0] = True
            self.episode_start[1:] |= done_event[:-1]
        self.shape_pair = compute_shape_reward_pair(self.mask_codes, self.reward_pair, done_event, config)
        # Winners-only actor: which rally (and its winner) each frame belongs to.
        self.won = rally_winner_mask(self.reward_pair, done_event)
        # Value heads are trained on full data via calibrated Monte-Carlo discounted returns
        # (the target the PPO critic should warm-start to), regardless of the actor filter.
        self.value_targets: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        for side_id in (0, 1):
            score = perspective_score_reward(self.reward_pair, side_id)
            shape = perspective_shape_reward(self.shape_pair, side_id)
            score_target, score_mask = discounted_return_and_mask(score, boundary_event, config.score_gamma)
            shape_target, shape_mask = discounted_return_and_mask(shape, boundary_event, config.shape_gamma)
            self.value_targets[side_id] = (score_target, score_mask, shape_target, shape_mask)

    def action_mask(self, t: int, side_id: int) -> float:
        if not bool(getattr(self.config, "bc_winners_only_actor", True)):
            return 1.0
        return 1.0 if bool(self.won[int(t), int(side_id)]) else 0.0

    def action(self, t: int, side_id: int) -> np.ndarray:
        if int(side_id) == 0:
            return np.asarray(self.data["action_left"][t], dtype=np.int64)
        return action_to_canonical(self.data["action_right"][t], side_id=1)


def discover_human_files(config: Config) -> List[Path]:
    root = resolve_path(config.human_data_dir)
    if root.is_file():
        return [root]
    return sorted(root.glob("*.npy"))


class BehaviorCloningDataset(Dataset):
    """All human left/right samples converted into canonical left-side view."""

    def __init__(self, config: Config, files: Sequence[Path] | None = None) -> None:
        self.config = config
        paths = list(files) if files is not None else discover_human_files(config)
        if not paths:
            raise FileNotFoundError(f"No human .npy files found under {resolve_path(config.human_data_dir)}")
        self.files = [HumanFile(path, config) for path in paths]
        self.samples: List[BCSample] = []
        for file_id, human_file in enumerate(self.files):
            for side_id in (0, 1):
                for t in range(human_file.length):
                    self.samples.append(BCSample(file_id=file_id, t=t, side_id=side_id))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        sample = self.samples[int(index)]
        human_file = self.files[sample.file_id]
        obs = stack_window(
            human_file.mask_codes,
            sample.t,
            self.config.stack_size,
            sample.side_id,
            episode_start=human_file.episode_start,
        )
        action = human_file.action(sample.t, sample.side_id)
        score_target, score_mask, shape_target, shape_mask = human_file.value_targets[sample.side_id]
        return {
            "obs": torch.from_numpy(obs).float(),
            "action": torch.from_numpy(action.astype(np.int64)).long(),
            "action_mask": torch.tensor(human_file.action_mask(sample.t, sample.side_id), dtype=torch.float32),
            "score_target": torch.tensor(float(score_target[sample.t]), dtype=torch.float32),
            "score_mask": torch.tensor(float(score_mask[sample.t]), dtype=torch.float32),
            "shape_target": torch.tensor(float(shape_target[sample.t]), dtype=torch.float32),
            "shape_mask": torch.tensor(float(shape_mask[sample.t]), dtype=torch.float32),
        }


def scan_human_data(config: Config) -> Dict[str, object]:
    files = discover_human_files(config)
    total_steps = 0
    reward_sum = np.zeros(2, dtype=np.int64)
    left_counts = np.zeros((3, 3), dtype=np.int64)
    right_counts = np.zeros((3, 3), dtype=np.int64)
    for path in files:
        data = np.load(path, mmap_mode="r", allow_pickle=False)
        total_steps += len(data)
        reward_sum += np.asarray(data["reward"], dtype=np.int64).sum(axis=0)
        for dim in range(3):
            left_counts[dim] += np.bincount(data["action_left"][:, dim], minlength=3)
            right_counts[dim] += np.bincount(data["action_right"][:, dim], minlength=3)
    return {
        "files": len(files),
        "total_steps": int(total_steps),
        "canonical_samples": int(total_steps * 2),
        "reward_sum": reward_sum.tolist(),
        "left_action_counts": left_counts.tolist(),
        "right_action_counts": right_counts.tolist(),
    }
