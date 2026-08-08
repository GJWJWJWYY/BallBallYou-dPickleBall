"""Collect PPO rollouts from multiple Unity processes."""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import queue
import shutil
import signal
import sys
import time
import traceback
from collections import deque
from pathlib import Path
from typing import Dict, List, Tuple

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from PIL import Image

from Final_Project.config import Config, add_path_arguments, make_config, path_overrides_from_args, resolve_path
from Final_Project.model import Agent
from Final_Project.policy_pool import historical_model_spec, latest_model_spec, load_checkpoint
from Final_Project.ppo_buffer import ROLLOUT_DTYPE
from Final_Project.preprocess import (
    action_from_canonical,
    cache_path_for_npy,
    canonicalize_mask_code,
    code_to_float,
    load_or_create_mask_codes,
    signed_mask_code,
)
from Final_Project.rewards import normalize_score_pair
from Final_Project.unity_env import create_unity_env, crop_shared_observation, resolve_unity_path


class PolicyRunner:
    def __init__(self, config: Config, checkpoint_path: str | Path, side_id: int, model_id: str) -> None:
        self.config = config
        self.side_id = int(side_id)
        self.model_id = str(model_id)
        device_name = config.rollout_policy_device
        if device_name == "auto":
            device_name = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device_name)
        self.model = Agent(
            input_shape=(config.stack_size, config.frame_height, config.frame_width),
            impala_channels=config.impala_channels,
            hidden_dim=config.hidden_dim,
        ).to(self.device)
        load_checkpoint(Path(checkpoint_path), self.model, optimizer=None, device=self.device)
        self.model.eval()
        self.frames: deque[np.ndarray] = deque(maxlen=config.stack_size)

    def reset(self) -> None:
        self.frames.clear()

    def _obs_stack_from_mask_code(self, mask_code: np.ndarray) -> torch.Tensor:
        code = canonicalize_mask_code(mask_code, self.side_id)
        self.frames.append(code)
        frames = list(self.frames)
        if len(frames) < self.config.stack_size:
            frames = [frames[0]] * (self.config.stack_size - len(frames)) + frames
        stack = code_to_float(np.stack(frames, axis=0)).astype(np.float32, copy=False)
        return torch.from_numpy(stack[None]).to(self.device).float()

    def _obs_stack(self, frame_rgb: np.ndarray) -> torch.Tensor:
        return self._obs_stack_from_mask_code(signed_mask_code(frame_rgb))

    @torch.inference_mode()
    def act_from_mask_code(self, mask_code: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float, float, float]:
        obs = self._obs_stack_from_mask_code(mask_code)
        deterministic = self.config.action_mode == "argmax"
        action, logprob, _entropy, score_value, shape_value = self.model.get_action_and_value(
            obs,
            action=None,
            deterministic=deterministic,
        )
        canonical_action = action[0].cpu().numpy().astype(np.int64)
        env_action = action_from_canonical(canonical_action, self.side_id).astype(np.int32)
        return (
            env_action,
            canonical_action.astype(np.int16),
            float(logprob[0].cpu()),
            float(score_value[0].cpu()),
            float(shape_value[0].cpu()),
        )

    @torch.inference_mode()
    def act(self, frame_rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float, float, float]:
        return self.act_from_mask_code(signed_mask_code(frame_rgb))


def specs_for_env(
    config: Config,
    stage: str,
    env_index: int,
    rng: np.random.Generator,
    force_selfplay: bool = False,
) -> Tuple[Dict[str, object], Dict[str, object], bool, bool]:
    if config.rollout_checkpoint_path:
        checkpoint_path = resolve_path(config.rollout_checkpoint_path)
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Configured rollout checkpoint does not exist: {checkpoint_path}")
        fixed = {
            "model_id": checkpoint_path.stem,
            "checkpoint_path": str(checkpoint_path),
            "step": 0,
            "tag": "fixed_rollout_checkpoint",
        }
        return fixed, fixed, True, True
    latest = latest_model_spec(config)
    if latest is None:
        raise FileNotFoundError("No latest/bc checkpoint found. Run train_bc.py first.")
    if stage == "initial":
        return latest, latest, True, True
    if stage != "pool":
        raise ValueError(f"Unsupported rollout stage: {stage}")
    if force_selfplay:
        # Latest-vs-latest self-play env: both sides are the newest model and BOTH are trained --
        # the same frames yield two training perspectives (the buffer already materializes any side
        # whose train flag is set, exactly like the initial stage).
        return latest, latest, True, True
    historical = historical_model_spec(config, allow_latest=False, rng=rng)
    if env_index % 2 == 0:
        return latest, historical, True, False
    return historical, latest, False, True


def save_records(
    output_dir: Path,
    env_index: int,
    run_name: str,
    records: List[Tuple],
    metadata: Dict[str, object],
    incomplete: bool = False,
) -> Path | None:
    if not records:
        return None
    output_dir.mkdir(parents=True, exist_ok=True)
    data = np.empty(len(records), dtype=ROLLOUT_DTYPE)
    for idx, record in enumerate(records):
        (
            frame,
            action_left,
            action_right,
            reward,
            done,
            train_left,
            train_right,
            episode_start,
            old_logprob,
            old_score_value,
            old_shape_value,
        ) = record
        data["frame"][idx] = frame
        data["action_left"][idx] = np.asarray(action_left, dtype=np.int16)
        data["action_right"][idx] = np.asarray(action_right, dtype=np.int16)
        data["reward"][idx] = np.asarray(reward, dtype=np.int8)
        data["done"][idx] = bool(done)
        data["episode_start"][idx] = bool(episode_start)
        data["train_left"][idx] = bool(train_left)
        data["train_right"][idx] = bool(train_right)
        data["old_logprob"][idx] = np.asarray(old_logprob, dtype=np.float32)
        data["old_score_value"][idx] = np.asarray(old_score_value, dtype=np.float32)
        data["old_shape_value"][idx] = np.asarray(old_shape_value, dtype=np.float32)
    score = data["reward"].sum(axis=0)
    prefix = "incomplete_" if incomplete else ""
    path = output_dir / (
        f"{prefix}rollout_env_{env_index:02d}_{run_name}_steps_{len(records):06d}_"
        f"score_{int(score[0])}_{int(score[1])}.npy"
    )
    np.save(path, data)
    png_dir = None
    if config_export_rollout_pngs(metadata):
        png_dir = export_record_pngs(path, data)
    sidecar = {
        **metadata,
        "path": str(path),
        "incomplete": bool(incomplete),
        "saved_steps": int(len(data)),
        "saved_score_left": int(score[0]),
        "saved_score_right": int(score[1]),
        "png_dir": str(png_dir) if png_dir else None,
    }
    path.with_suffix(".json").write_text(json.dumps(sidecar, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def config_export_rollout_pngs(metadata: Dict[str, object]) -> bool:
    return bool(metadata.get("export_rollout_pngs", False))


def export_record_pngs(path: Path, data: np.ndarray) -> Path:
    png_dir = rollout_png_dir(path)
    png_dir.mkdir(parents=True, exist_ok=True)
    for index, frame in enumerate(data["frame"]):
        Image.fromarray(frame).save(png_dir / f"frame_{index:06d}.png")
    return png_dir


def rollout_png_dir(path: Path) -> Path:
    stem_path = path.with_suffix("")
    return stem_path.parent / f"{stem_path.name}_frames"


def split_complete_records(records: List[Tuple]) -> Tuple[List[Tuple], List[Tuple], int | None]:
    last_score = None
    for index, record in enumerate(records):
        reward = np.asarray(record[3])
        if np.abs(reward).sum() > 0:
            last_score = index
    if last_score is None:
        return [], records, None
    return records[: last_score + 1], records[last_score + 1 :], last_score


def cleanup_processes(
    processes: List[Tuple[int, mp.Process]],
    *,
    join_timeout: float = 10.0,
    terminate_timeout: float = 5.0,
    kill_timeout: float = 2.0,
) -> Dict[int, str]:
    """Ensure Unity worker processes cannot leak into the next PPO iteration."""
    forced: Dict[int, str] = {}
    kill_signal = getattr(signal, "SIGKILL", signal.SIGTERM)

    def signal_worker_tree(process: mp.Process, sig: signal.Signals) -> None:
        if process.pid is None:
            return
        if hasattr(os, "killpg"):
            try:
                pgid = os.getpgid(process.pid)
            except ProcessLookupError:
                pgid = process.pid
            except Exception:
                pgid = None
            if pgid == process.pid:
                try:
                    os.killpg(pgid, sig)
                    return
                except ProcessLookupError:
                    return
                except Exception:
                    pass
        if process.is_alive():
            if sig == kill_signal:
                process.kill()
            else:
                process.terminate()

    for _env_index, process in processes:
        process.join(timeout=join_timeout)
    for env_index, process in processes:
        if process.is_alive():
            forced[int(env_index)] = "terminated after collection timeout"
            print(f"[collect] terminating stuck env {env_index:02d} pid={process.pid}", flush=True)
            signal_worker_tree(process, signal.SIGTERM)
    for env_index, process in processes:
        if int(env_index) in forced:
            process.join(timeout=terminate_timeout)
            signal_worker_tree(process, signal.SIGTERM)
    for env_index, process in processes:
        if process.is_alive():
            forced[int(env_index)] = "killed after terminate timeout"
            print(f"[collect] killing stuck env {env_index:02d} pid={process.pid}", flush=True)
            signal_worker_tree(process, kill_signal)
            process.join(timeout=kill_timeout)
            signal_worker_tree(process, kill_signal)
    return forced


def stutter_probs_for_match(config: Config, rng: np.random.Generator) -> Tuple[float, float, float]:
    """Draw this match's per-decision probabilities of holding the learner action for 1/2/3 frames,
    each from its configured [min, max] range. The cumulative probability is capped below 1 so a
    real decision can always happen. Returns (p1, p2, p3)."""

    def draw(rng_pair) -> float:
        lo, hi = float(rng_pair[0]), float(rng_pair[1])
        lo = max(0.0, lo)
        hi = max(lo, hi)
        return float(rng.uniform(lo, hi)) if hi > lo else lo

    p1 = draw(config.rollout_stutter_skip1_prob_range)
    p2 = draw(config.rollout_stutter_skip2_prob_range)
    p3 = draw(config.rollout_stutter_skip3_prob_range)
    total = p1 + p2 + p3
    if total > 0.95:
        scale = 0.95 / total
        p1, p2, p3 = p1 * scale, p2 * scale, p3 * scale
    return (p1, p2, p3)


def sample_skip_length(probs: Tuple[float, float, float], rng: np.random.Generator) -> int:
    """Given (p1, p2, p3), return how many frames to hold after this decision: 0 (no skip), 1, 2 or 3."""
    p1, p2, p3 = probs
    u = float(rng.random())
    if u < p1:
        return 1
    if u < p1 + p2:
        return 2
    if u < p1 + p2 + p3:
        return 3
    return 0


def fold_held_reward(prev: Tuple, reward_pair: np.ndarray, done: bool) -> Tuple:
    """Fold a held (skipped, unsaved) frame's reward/done into the prior decision record, so a point
    scored during a stutter streak is still credited to the held action and no done is lost."""
    folded_reward = (np.asarray(prev[3]).astype(np.int16) + np.asarray(reward_pair).astype(np.int16)).astype(np.int8)
    folded_done = bool(prev[4] or done)
    return (prev[0], prev[1], prev[2], folded_reward, folded_done) + tuple(prev[5:])


def rng_for_env(config: Config, env_index: int, run_nonce: int = 0) -> np.random.Generator:
    """Per-(run, env) RNG. The run nonce (the rollout dir's time_ns) is mixed into the seed so the
    clean-env choice, this env's stutter rate, and its opponent draw are re-randomized every rollout.
    Without it (when the seed was just config.seed + env_index) every round re-seeded identically:
    the opponent pick consumes exactly one fixed draw, so the very next draw -- the clean decision --
    was the same for a given env on every round, freezing the "clean" set to fixed env indices."""
    return np.random.default_rng([int(config.seed), int(run_nonce), int(env_index)])


def run_nonce_from_output_dir(output_dir: str | Path) -> int:
    """Extract the time_ns suffix from a collect_<stage>_<date>_<ns> run dir for use as the per-run
    seed nonce. Returns 0 if the suffix is missing/unparseable (degrades to per-env-only seeding)."""
    try:
        return int(Path(output_dir).name.rsplit("_", 1)[1])
    except (ValueError, IndexError):
        return 0


def _run_role_rng(config: Config, run_nonce: int) -> np.random.Generator:
    """The per-run role RNG. Every worker derives the SAME stream from (seed, run_nonce) -- both
    identical across a run's workers -- so per-run env-role choices (self-play set, clean set) need
    no inter-process coordination. The self-play draw always comes FIRST on this stream, so the two
    sets are consistent and disjoint no matter which helper a worker calls."""
    return np.random.default_rng([int(config.seed), int(run_nonce)])


def _draw_selfplay(config: Config, num_envs: int, run_rng: np.random.Generator) -> frozenset:
    count = int(getattr(config, "rollout_selfplay_env_count", 0))
    num_envs = int(num_envs)
    if count <= 0 or num_envs <= 0:
        return frozenset()
    if count >= num_envs:
        return frozenset(range(num_envs))
    return frozenset(int(i) for i in run_rng.choice(num_envs, size=count, replace=False))


def selfplay_env_indices(config: Config, num_envs: int, run_nonce: int) -> frozenset:
    """Return which env indices play latest-vs-latest with BOTH sides trained this run (pool stage).
    A FIXED number (rollout_selfplay_env_count) chosen uniformly at random each run; rotates
    run-to-run, identical across the run's workers. Empty when the count is <= 0."""
    return _draw_selfplay(config, num_envs, _run_role_rng(config, run_nonce))


def clean_env_indices(config: Config, num_envs: int, run_nonce: int) -> frozenset:
    """Return which env indices play FULLY clean (no stutter) this run, chosen UNIFORMLY AT RANDOM
    from the envs NOT selected for self-play (self-play envs are always clean anyway and must not
    consume clean slots). A FIXED count (rollout_stutter_clean_env_count) keeps the clean/stutter
    split constant round-to-round while which envs are clean still rotates. Empty when stutter is
    disabled or the count is <= 0; all non-self-play envs when the count >= their number."""
    if not bool(getattr(config, "rollout_stutter_enabled", False)):
        return frozenset()
    count = int(getattr(config, "rollout_stutter_clean_env_count", 0))
    num_envs = int(num_envs)
    if count <= 0 or num_envs <= 0:
        return frozenset()
    run_rng = _run_role_rng(config, run_nonce)
    selfplay = _draw_selfplay(config, num_envs, run_rng)  # same first draw as selfplay_env_indices
    remaining = [i for i in range(num_envs) if i not in selfplay]
    if not remaining:
        return frozenset()
    if count >= len(remaining):
        return frozenset(remaining)
    return frozenset(int(remaining[i]) for i in run_rng.choice(len(remaining), size=count, replace=False))


def run_one_env(env_index: int, config: Config, stage: str, output_dir: str, result_queue) -> None:
    if hasattr(os, "setsid"):
        try:
            os.setsid()
        except Exception:
            pass
    # Each collection worker is one of many processes; without this, every worker's
    # PyTorch/BLAS spawns ~one thread per core, so N workers oversubscribe the CPU
    # (N x cores threads) and thrash instead of running in parallel. Pin to a small
    # count so workers actually run concurrently.
    threads = max(1, int(getattr(config, "rollout_worker_threads", 1)))
    for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[_var] = str(threads)
    try:
        torch.set_num_threads(threads)
    except Exception:
        pass
    env = None
    run_name = time.strftime("%Y%m%d_%H%M%S")
    started = time.time()
    run_nonce = run_nonce_from_output_dir(output_dir)
    rng = rng_for_env(config, env_index, run_nonce)
    records: List[Tuple] = []
    summary: Dict[str, object] = {
        "env_index": int(env_index),
        "stage": stage,
        "steps": 0,
        "points": 0,
        "score_left": 0,
        "score_right": 0,
        "stutter_skipped": 0,
        "stutter_clean_env": False,
        "selfplay_env": False,
        "last_error": None,
    }
    try:
        # Latest-vs-latest self-play envs exist only in the pool stage (initial is already
        # latest-vs-latest with both sides trained).
        selfplay_env = stage == "pool" and env_index in selfplay_env_indices(config, config.num_envs, run_nonce)
        summary["selfplay_env"] = bool(selfplay_env)
        left_spec, right_spec, train_left, train_right = specs_for_env(
            config, stage, env_index, rng, force_selfplay=selfplay_env
        )
        summary.update(
            {
                "left_model_id": left_spec.get("model_id", "unknown"),
                "right_model_id": right_spec.get("model_id", "unknown"),
                "train_left": bool(train_left),
                "train_right": bool(train_right),
            }
        )
        # Stagger the simultaneous boot of num_envs Unity instances (plus per-worker torch/grpc
        # init): the launch stampede on a busy disk is what pushes the slowest handshakes past the
        # timeout. Costs at most ~0.75s * num_envs of the collection budget for the last env.
        time.sleep(0.75 * int(env_index))
        env = create_unity_env(config, env_index)
        observation = env.reset()
        if len(env.agents) < 2:
            raise RuntimeError(f"Expected two agents, got {env.agents}")
        left_agent, right_agent = env.agents[0], env.agents[1]
        left_policy = PolicyRunner(config, left_spec["checkpoint_path"], side_id=0, model_id=str(left_spec.get("model_id", "left")))
        right_policy = PolicyRunner(config, right_spec["checkpoint_path"], side_id=1, model_id=str(right_spec.get("model_id", "right")))
        match_score = np.zeros(2, dtype=np.int32)
        episode_start = True
        # Stutter (frame-skip) augmentation state. Applied ONLY to the learner side (the side being
        # trained); the opponent always acts in real time. On held frames the learner policy is NOT
        # called -- so its frame-stack deque skips that frame exactly like the competition driver,
        # and the held frame is not saved -- and the held frame's reward/done fold into the decision
        # record so no score is lost. A streak never crosses a point/match boundary.
        stutter_on = bool(getattr(config, "rollout_stutter_enabled", False))
        # Self-play envs (both sides trained) always run clean: a held (skipped, unsaved) frame
        # would also discard the real-time side's data for that frame, so stutter and both-side
        # training are incompatible by construction.
        if selfplay_env:
            stutter_on = False
        # Keep a fixed number of envs fully clean (no stutter) so the policy still trains on zero-delay
        # data and does not over-specialize to the handicap. The clean set is derived from
        # (seed, run_nonce), so it is identical across this run's workers and rotates run-to-run.
        if stutter_on and env_index in clean_env_indices(config, config.num_envs, run_nonce):
            stutter_on = False
            summary["stutter_clean_env"] = True
        learner_side = 0 if bool(train_left) else 1
        stutter_probs = stutter_probs_for_match(config, rng) if stutter_on else (0.0, 0.0, 0.0)
        held_remaining = 0
        held_learner_env = None

        # Competition-phase loop (V11-style).
        # The competition driver never waits for inference: it submits env.step within ~0.5ms of a
        # frame's arrival, whereas this loop used to submit only AFTER preprocessing + inference
        # (~+5-7ms). The engine keeps simulating in real time during that gap with the PREVIOUS
        # action still applied, so the submission phase fixes what fraction of every frame period
        # still runs the old action -- and the policy's contact timing calibrates to whatever
        # fraction it trained on (V3 late phase: 2 pts vs V11 early phase: 8 pts per 600s mirror
        # play; same fps, same execute-previous-action semantics). Training must therefore live in
        # the competition's timing world: submit the PREVIOUS decision's actions immediately on
        # frame receipt, and run mask + inference AFTER env.step. Two consequences, both exactly
        # matching the competition driver:
        #   - a decision computed from frame N acts during the N+1 -> N+2 transition, so its
        #     record is kept `pending` and completed with the NEXT env.step's reward/done;
        #   - the first step after any reset submits the carried-over previous action (the
        #     driver's shared action variable persists across points too); that step's reward
        #     credits no record.
        next_action_left_env = np.zeros(3, dtype=np.int32)
        next_action_right_env = np.zeros(3, dtype=np.int32)
        pending = None       # decision record awaiting the next step's reward/done
        reward_sink = "drop"  # next step's reward goes to: "pending" | "last" (held reuse) | "drop"

        while time.time() - started < float(config.collect_seconds):
            if not env.agents:
                observation = env.reset()
                if len(env.agents) >= 2:
                    left_agent, right_agent = env.agents[0], env.agents[1]
                left_policy.reset()
                right_policy.reset()
                match_score[:] = 0
                episode_start = True
                held_remaining = 0
                pending = None
                reward_sink = "drop"
                if stutter_on:
                    stutter_probs = stutter_probs_for_match(config, rng)
                continue

            # Cheap slicing only before the submit; all expensive work runs after env.step.
            frame = crop_shared_observation(observation, left_agent, config)
            observation, rewards, dones, _infos = env.step(
                {left_agent: next_action_left_env, right_agent: next_action_right_env}
            )
            raw_reward_pair = np.rint(
                [
                    float(rewards.get(left_agent, 0.0)),
                    float(rewards.get(right_agent, 0.0)),
                ]
            ).astype(np.int8)
            reward_pair = normalize_score_pair(raw_reward_pair[None])[0].astype(np.int8)
            score_event = bool(np.abs(reward_pair).sum() > 0)
            raw_done = bool(dones.get(left_agent, False) or dones.get(right_agent, False))
            match_score += reward_pair.astype(np.int32)
            match_done = bool(match_score.max() >= int(config.match_reset_score))
            # `done` marks only the match/env-reset boundary, so the obs stack stays continuous
            # within a 21-point match and resets only when the env actually resets. Per-point
            # score boundaries are recovered from the reward (score_event) where they are needed
            # for GAE credit and dense-reward resets, so those are unaffected.
            done = bool(raw_done or match_done)

            # Credit this step's reward/done to the action that actually acted in it: the pending
            # decision (normal case), the held decision being reused (fold, frame not saved), or
            # nothing (the stale-action step right after a reset).
            if reward_sink == "pending" and pending is not None:
                records.append(pending[:3] + (reward_pair, done) + pending[3:])
                pending = None
            elif reward_sink == "last" and records:
                records[-1] = fold_held_reward(records[-1], reward_pair, done)

            summary["steps"] = int(summary["steps"]) + 1
            summary["score_left"] = int(summary["score_left"]) + int(reward_pair[0])
            summary["score_right"] = int(summary["score_right"]) + int(reward_pair[1])
            summary["points"] = int(summary["points"]) + int(score_event)

            if raw_done or match_done:
                observation = env.reset()
                if len(env.agents) >= 2:
                    left_agent, right_agent = env.agents[0], env.agents[1]
                left_policy.reset()
                right_policy.reset()
                match_score[:] = 0
                episode_start = True
                held_remaining = 0
                pending = None
                reward_sink = "drop"
                if stutter_on:
                    stutter_probs = stutter_probs_for_match(config, rng)
                # The frame grabbed above belongs to the finished match; decide fresh next loop.
                continue
            if score_event:
                held_remaining = 0  # never let a stutter streak span a point boundary

            mask_code = signed_mask_code(frame)
            if held_remaining > 0:
                # Held frame: the learner reuses its last decision's action and does NOT see this
                # frame (no policy call, so its stack gaps); the opponent still acts fresh. The
                # reuse is submitted next step and its reward folds into the held decision record.
                held_remaining -= 1
                summary["stutter_skipped"] = int(summary["stutter_skipped"]) + 1
                if learner_side == 0:
                    next_action_left_env = held_learner_env
                    (next_action_right_env, _arc, _rlp, _rsv, _rshv) = right_policy.act_from_mask_code(mask_code)
                else:
                    next_action_right_env = held_learner_env
                    (next_action_left_env, _alc, _llp, _lsv, _lshv) = left_policy.act_from_mask_code(mask_code)
                reward_sink = "last"
                continue

            (
                action_left_env,
                action_left_canonical,
                left_logprob,
                left_score_value,
                left_shape_value,
            ) = left_policy.act_from_mask_code(mask_code)
            (
                action_right_env,
                action_right_canonical,
                right_logprob,
                right_score_value,
                right_shape_value,
            ) = right_policy.act_from_mask_code(mask_code)
            pending = (
                frame,
                action_left_canonical,
                action_right_canonical,
                bool(train_left),
                bool(train_right),
                bool(episode_start),
                np.asarray([left_logprob, right_logprob], dtype=np.float32),
                np.asarray([left_score_value, right_score_value], dtype=np.float32),
                np.asarray([left_shape_value, right_shape_value], dtype=np.float32),
            )
            episode_start = False
            next_action_left_env = action_left_env
            next_action_right_env = action_right_env
            reward_sink = "pending"
            # Possibly begin a stutter streak covering the following frames -- but not right after
            # a point (the transition just observed scored, so the next frames are a serve); any
            # boundary that arrives later cancels the remainder above.
            if stutter_on and not score_event:
                skip = sample_skip_length(stutter_probs, rng)
                if skip > 0:
                    held_remaining = skip
                    held_learner_env = action_left_env if learner_side == 0 else action_right_env
            # No per-point reset: the frame stack continues across scores within a match.
    except Exception:
        summary["last_error"] = traceback.format_exc()
        print(f"[collect env {env_index:02d}] failed:\n{summary['last_error']}", flush=True)
    finally:
        if env is not None:
            try:
                env.close()
            except Exception as exc:
                summary["last_error"] = (summary.get("last_error") or "") + f"\nclose failed: {exc}"
        complete, tail, last_score = split_complete_records(records)
        output = Path(output_dir)
        metadata = {
            **summary,
            "run_name": run_name,
            "last_complete_score_index": last_score,
            "unity_path": resolve_unity_path(config),
            "worker_id": config.worker_id_start + env_index,
            "export_rollout_pngs": bool(config.export_rollout_pngs),
        }
        saved = save_records(output, env_index, run_name, complete, metadata, incomplete=False)
        if saved is not None:
            try:
                # Build this rollout's mask cache NOW, inside the (already parallel) collection
                # worker, so the trainer's buffer construction finds every cache ready instead of
                # converting all files' frames single-threaded (the slow stage between collection
                # and the update: ~0.6 ms/frame serial). Fail-safe: on any error the trainer simply
                # rebuilds the cache lazily as before.
                load_or_create_mask_codes(saved, config)
            except Exception as exc:
                print(
                    f"[collect env {env_index:02d}] mask-cache warmup failed (trainer will rebuild lazily): {exc}",
                    flush=True,
                )
        tail_path = None
        if config.save_incomplete_diagnostics and tail:
            tail_path = save_records(
                resolve_path(config.diagnostics_dir) / "incomplete_rollouts",
                env_index,
                run_name,
                tail,
                metadata,
                incomplete=True,
            )
        summary["saved_path"] = str(saved) if saved else None
        summary["tail_path"] = str(tail_path) if tail_path else None
        summary["png_dir"] = str(rollout_png_dir(saved)) if saved and config.export_rollout_pngs else None
        summary["tail_png_dir"] = str(rollout_png_dir(tail_path)) if tail_path and config.export_rollout_pngs else None
        summary["saved_steps"] = len(complete)
        result_queue.put(summary)
        _total = max(1, int(summary["steps"]))
        _skipped = int(summary["stutter_skipped"])
        print(
            f"[collect env {env_index:02d}] steps={summary['steps']} points={summary['points']} "
            f"saved_steps={summary['saved_steps']} stutter_skipped={_skipped} "
            f"({100.0 * _skipped / _total:.1f}%) saved={saved}",
            flush=True,
        )


def _delete_rollout_frames(npy: Path, config: Config) -> None:
    """Delete one rollout's heavy data (.npy frames, mask cache, PNG dir); keep its .json."""
    try:
        cache = cache_path_for_npy(npy, config)
        if cache.exists():
            cache.unlink()
    except Exception:
        pass
    png_dir = rollout_png_dir(npy)
    if png_dir.exists():
        shutil.rmtree(png_dir, ignore_errors=True)
    try:
        npy.unlink()
    except Exception:
        pass


def _run_timestamp_key(run_dir: Path) -> int:
    """Sort key from the time.time_ns() suffix in collect_<stage>_<date>_<ns>. Robust to the
    directory mtime being bumped when we delete files inside it during pruning."""
    try:
        return int(run_dir.name.rsplit("_", 1)[1])
    except (ValueError, IndexError):
        return run_dir.stat().st_mtime_ns


def prune_old_rollout_runs(config: Config) -> int:
    """Keep only the most recent ``config.rollout_keep_runs`` collect_* runs' frame arrays.

    Older runs keep their ``.json`` sidecars and ``summary.json`` (so total frame counts stay
    queryable) but have their heavy ``.npy`` frames, mask cache, and PNG dirs deleted. The
    flat ``diagnostics/incomplete_rollouts`` tails are pruned the same way (most recent
    keep*num_envs kept). Returns the number of completed runs whose frames were pruned.
    0/negative keep = no-op.
    """
    keep = int(getattr(config, "rollout_keep_runs", 0))
    if keep <= 0:
        return 0
    pruned = 0
    root = resolve_path(config.rollout_dir)
    if root.is_dir():
        runs = [child for child in root.iterdir() if child.is_dir() and child.name.startswith("collect_")]
        runs.sort(key=_run_timestamp_key, reverse=True)
        for run in runs[keep:]:
            npys = list(run.glob("*.npy"))
            if not npys:
                continue
            for npy in npys:
                _delete_rollout_frames(npy, config)
            pruned += 1
    incomplete = resolve_path(config.diagnostics_dir) / "incomplete_rollouts"
    if incomplete.is_dir():
        tails = sorted(incomplete.glob("*.npy"), key=lambda f: f.stat().st_mtime_ns, reverse=True)
        keep_tails = max(1, keep) * max(1, int(getattr(config, "num_envs", 1)))
        for npy in tails[keep_tails:]:
            _delete_rollout_frames(npy, config)
    return pruned


def run_collection(config: Config, stage: str = "initial") -> List[Dict[str, object]]:
    run_dir = resolve_path(config.rollout_dir) / f"collect_{stage}_{time.strftime('%Y%m%d_%H%M%S')}_{time.time_ns()}"
    run_dir.mkdir(parents=True, exist_ok=True)
    pruned = prune_old_rollout_runs(config)
    if pruned:
        print(f"[collect] pruned frame data from {pruned} old rollout run(s); kept metadata", flush=True)
    print(f"[collect] unity={resolve_unity_path(config)}")
    print(f"[collect] stage={stage} num_envs={config.num_envs} seconds={config.collect_seconds} output={run_dir}")
    if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
        print("[collect] DISPLAY is empty; run through xvfb-run for visual Unity.", flush=True)

    ctx = mp.get_context("spawn")
    result_queue = ctx.Queue()
    processes = []
    summaries: Dict[int, Dict[str, object]] = {}
    try:
        for env_index in range(config.num_envs):
            process = ctx.Process(target=run_one_env, args=(env_index, config, stage, str(run_dir), result_queue))
            process.start()
            processes.append((env_index, process))

        while len(summaries) < config.num_envs:
            try:
                item = result_queue.get(timeout=1.0)
                summaries[int(item["env_index"])] = item
            except queue.Empty:
                if all(not process.is_alive() for _env_index, process in processes):
                    break
    except BaseException:
        cleanup_processes(processes, join_timeout=0.0, terminate_timeout=2.0, kill_timeout=1.0)
        raise
    forced = cleanup_processes(processes)
    for env_index, process in processes:
        if env_index not in summaries:
            summaries[env_index] = {
                "env_index": int(env_index),
                "stage": stage,
                "steps": 0,
                "points": 0,
                "score_left": 0,
                "score_right": 0,
                "last_error": forced.get(env_index) or f"worker exited without summary, exitcode={process.exitcode}",
                "saved_path": None,
                "tail_path": None,
                "saved_steps": 0,
            }
    ordered = [summaries[key] for key in sorted(summaries)]
    (run_dir / "summary.json").write_text(json.dumps(ordered, ensure_ascii=False, indent=2), encoding="utf-8")
    return ordered


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    add_path_arguments(parser, unity=True)
    parser.add_argument("--stage", choices=["initial", "pool"], default="initial")
    parser.add_argument("--num-envs", type=int, default=None)
    parser.add_argument("--collect-seconds", type=float, default=None)
    parser.add_argument("--worker-id-start", type=int, default=None)
    parser.add_argument("--base-port", type=int, default=None)
    parser.add_argument("--policy-device", type=str, default=None)
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--action-mode", choices=["sample", "argmax"], default=None)
    parser.add_argument("--save-pngs", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = make_config(
        num_envs=args.num_envs,
        collect_seconds=args.collect_seconds,
        worker_id_start=args.worker_id_start,
        base_port=args.base_port,
        rollout_policy_device=args.policy_device,
        rollout_checkpoint_path=args.checkpoint,
        action_mode=args.action_mode,
        export_rollout_pngs=args.save_pngs,
        **path_overrides_from_args(args),
    )
    run_collection(config, stage=args.stage)


if __name__ == "__main__":
    main()
