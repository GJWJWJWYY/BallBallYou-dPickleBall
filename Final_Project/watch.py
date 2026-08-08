"""Run one visible Unity game between two Final_Project checkpoints."""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Tuple

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from Final_Project.collect_rollouts import PolicyRunner, sample_skip_length
from Final_Project.config import add_path_arguments, make_config, path_overrides_from_args, resolve_path
from Final_Project.policy_pool import bc_final_checkpoint_path, latest_checkpoint_path
from Final_Project.preprocess import signed_mask_code
from Final_Project.rewards import normalize_score_pair
from Final_Project.unity_env import create_unity_env, crop_shared_observation, resolve_unity_path


CHECKPOINT_ALIASES = {
    "bc": "bc_final",
    "bc_final": "bc_final",
    "latest": "latest",
}


def resolve_checkpoint(raw: str, config) -> Path:
    key = CHECKPOINT_ALIASES.get(str(raw), str(raw))
    if key == "bc_final":
        path = bc_final_checkpoint_path(config)
    elif key == "latest":
        path = latest_checkpoint_path(config)
    else:
        path = resolve_path(key)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint does not exist: {path}")
    return path


def action_text(action: np.ndarray) -> str:
    values = [int(value) for value in np.asarray(action).reshape(-1).tolist()]
    return "[" + ",".join(str(value) for value in values) + "]"


def score_pair_from_rewards(rewards: dict, left_agent: str, right_agent: str) -> np.ndarray:
    raw = np.rint(
        [
            float(rewards.get(left_agent, 0.0)),
            float(rewards.get(right_agent, 0.0)),
        ]
    ).astype(np.int8)
    return normalize_score_pair(raw[None])[0].astype(np.int8)


def fixed_stutter_probs(p1: float, p2: float, p3: float) -> Tuple[float, float, float]:
    """Build one side's fixed per-decision probabilities of holding its action for 1/2/3 frames.
    Negatives are clamped to 0 and the cumulative probability is capped below 1 (like
    collect_rollouts.stutter_probs_for_match) so a real decision can always happen."""
    p1, p2, p3 = max(0.0, float(p1)), max(0.0, float(p2)), max(0.0, float(p3))
    total = p1 + p2 + p3
    if total > 0.95:
        scale = 0.95 / total
        p1, p2, p3 = p1 * scale, p2 * scale, p3 * scale
    return (p1, p2, p3)


class ManualController:
    """Human keyboard control for one side. Produces the 3-dim env action [vertical, horizontal,
    rotation], each 0=none / 1,2=opposite directions (the same encoding the policy emits):
        Up/Down arrows    -> vertical    (Up=1, Down=2)
        Right/Left arrows -> horizontal  (Right=1, Left=2)
        x / z             -> rotation    (x=1, z=2)
    Keys are read by a global pynput listener, so the Unity window can keep focus while you play.
    Whatever the chosen arrow does on screen depends on which side you control; just watch and adapt."""

    CONTROLS = "arrows = move (Up/Down/Left/Right), x/z = rotate"

    def __init__(self) -> None:
        from pynput import keyboard  # imported lazily so non-manual runs need no keyboard backend

        self._keys: set = set()
        self._listener = keyboard.Listener(on_press=self._on_press, on_release=self._on_release)

    @staticmethod
    def _token(key):
        char = getattr(key, "char", None)
        if char:
            return char.lower()
        return getattr(key, "name", None)  # special keys -> 'up','down','left','right',...

    def _on_press(self, key) -> None:
        token = self._token(key)
        if token:
            self._keys.add(token)

    def _on_release(self, key) -> None:
        token = self._token(key)
        if token:
            self._keys.discard(token)

    def start(self) -> None:
        self._listener.start()

    def stop(self) -> None:
        try:
            self._listener.stop()
        except Exception:
            pass

    def env_action(self) -> np.ndarray:
        keys = self._keys
        action = [0, 0, 0]
        if "up" in keys:
            action[0] = 1
        if "down" in keys:
            action[0] = 2
        if "right" in keys:
            action[1] = 1
        if "left" in keys:
            action[1] = 2
        if "x" in keys:
            action[2] = 1
        if "z" in keys:
            action[2] = 2
        return np.asarray(action, dtype=np.int32)


def should_stop(started: float, steps: int, points: int, args: argparse.Namespace) -> bool:
    if args.max_steps > 0 and steps >= args.max_steps:
        return True
    if args.max_points > 0 and points >= args.max_points:
        return True
    if args.max_seconds > 0 and time.time() - started >= args.max_seconds:
        return True
    return False


def print_header(args: argparse.Namespace, config, left_checkpoint: Path, right_checkpoint: Path) -> None:
    print("[watch] visible Unity self-play", flush=True)
    print(f"[watch] unity={resolve_unity_path(config)}", flush=True)
    print(f"[watch] left_checkpoint={left_checkpoint}", flush=True)
    print(f"[watch] right_checkpoint={right_checkpoint}", flush=True)
    print(
        f"[watch] policy_device={config.rollout_policy_device} action_mode={config.action_mode} "
        f"serve={config.serve_code} worker_id={config.worker_id_start}",
        flush=True,
    )
    if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
        print(
            "[watch] DISPLAY is empty. If you want to watch the Unity window, run this from a graphical desktop "
            "terminal instead of xvfb/no-display.",
            flush=True,
        )


def reset_match(env, left_policy: PolicyRunner, right_policy: PolicyRunner) -> Tuple[dict, str, str]:
    observation = env.reset()
    if len(env.agents) < 2:
        raise RuntimeError(f"Expected two agents after reset, got {env.agents}")
    left_policy.reset()
    right_policy.reset()
    return observation, env.agents[0], env.agents[1]


def watch(args: argparse.Namespace) -> None:
    config = make_config(
        unity_build_variant=args.unity_build_variant,
        worker_id_start=args.worker_id,
        base_port=args.base_port,
        serve_code=args.serve,
        initial_score_left=args.initial_score_left,
        initial_score_right=args.initial_score_right,
        match_reset_score=args.match_reset_score,
        rollout_policy_device=args.policy_device,
        action_mode=args.action_mode,
        **path_overrides_from_args(args),
    )
    threads = max(1, int(args.torch_threads))
    try:
        torch.set_num_threads(threads)
    except Exception:
        pass

    left_checkpoint = resolve_checkpoint(args.left_checkpoint, config)
    right_checkpoint = resolve_checkpoint(args.right_checkpoint, config)
    print_header(args, config, left_checkpoint, right_checkpoint)

    env = None
    started = time.time()
    steps = 0
    points = 0
    resets = 0
    match_score = np.zeros(2, dtype=np.int32)

    # Per-side frame-skip ("stutter"): watch how each checkpoint plays when it reuses its previous
    # action and its frame stack gaps -- the competition's "policy too slow" fallback, and what
    # training augments against. Each side is independent; a side whose skip probs are all 0 plays
    # clean. A held side does NOT call its policy, so its deque develops the same gaps as the real
    # competition driver. A streak never spans a point/match boundary (mirrors collect_rollouts).
    # Manual (human keyboard) control. Only ONE side may be manual at a time -- one human, one
    # keyboard. The manual side ignores its checkpoint/stutter and is driven by ManualController.
    left_manual = bool(args.left_manual)
    right_manual = bool(args.right_manual)
    if left_manual and right_manual:
        raise SystemExit(
            "[watch] only one side can be manual at a time (one human, one keyboard). "
            "Pass just --left-manual OR --right-manual."
        )
    manual_left = ManualController() if left_manual else None
    manual_right = ManualController() if right_manual else None
    for side, mc in (("left", manual_left), ("right", manual_right)):
        if mc is not None:
            try:
                mc.start()
                print(f"[watch] {side} = MANUAL ({ManualController.CONTROLS})", flush=True)
            except Exception as exc:
                print(f"[watch] WARNING: could not start keyboard listener for {side} manual: {exc}", flush=True)

    rng = np.random.default_rng(args.seed)
    left_probs = fixed_stutter_probs(args.left_skip1, args.left_skip2, args.left_skip3)
    right_probs = fixed_stutter_probs(args.right_skip1, args.right_skip2, args.right_skip3)
    # A manual side is a human, not a policy: never apply frame-skip to it.
    left_stutter_on = sum(left_probs) > 0.0 and not left_manual
    right_stutter_on = sum(right_probs) > 0.0 and not right_manual
    print(
        f"[watch] left_stutter={'on' if left_stutter_on else 'off'} skip1/2/3="
        f"({left_probs[0]:.2f},{left_probs[1]:.2f},{left_probs[2]:.2f})  "
        f"right_stutter={'on' if right_stutter_on else 'off'} skip1/2/3="
        f"({right_probs[0]:.2f},{right_probs[1]:.2f},{right_probs[2]:.2f})",
        flush=True,
    )
    left_held = 0
    right_held = 0
    left_held_action = None
    right_held_action = None
    left_skipped = 0
    right_skipped = 0
    # Last-known decision outputs, kept so logging during held frames still has values to show.
    left_canonical_action = np.zeros(3, dtype=np.int16)
    right_canonical_action = np.zeros(3, dtype=np.int16)
    left_env_action = np.zeros(3, dtype=np.int32)
    right_env_action = np.zeros(3, dtype=np.int32)
    left_score_value = right_score_value = 0.0
    left_shape_value = right_shape_value = 0.0

    try:
        left_policy = PolicyRunner(config, left_checkpoint, side_id=0, model_id="watch_left")
        right_policy = PolicyRunner(config, right_checkpoint, side_id=1, model_id="watch_right")
        env = create_unity_env(config, env_index=0)
        observation, left_agent, right_agent = reset_match(env, left_policy, right_policy)
        print(f"[watch] agents left={left_agent} right={right_agent}", flush=True)

        while not should_stop(started, steps, points, args):
            if not env.agents:
                observation, left_agent, right_agent = reset_match(env, left_policy, right_policy)
                match_score[:] = 0
                left_held = right_held = 0
                resets += 1
                print(f"[watch] reset after empty agent list resets={resets}", flush=True)
                continue

            frame = crop_shared_observation(observation, left_agent, config)
            mask_code = signed_mask_code(frame)

            # A held side reuses its previous action and skips its policy call (so its frame deque
            # gaps exactly like the competition driver when it cannot keep up); a deciding side acts.
            left_is_decision = left_held <= 0
            right_is_decision = right_held <= 0
            if left_manual:
                left_env_action = manual_left.env_action()
                left_canonical_action = left_env_action  # show the human's action in the log
            elif left_is_decision:
                left_env_action, left_canonical_action, _left_logprob, left_score_value, left_shape_value = (
                    left_policy.act_from_mask_code(mask_code)
                )
            else:
                left_env_action = left_held_action
                left_skipped += 1
            if right_manual:
                right_env_action = manual_right.env_action()
                right_canonical_action = right_env_action
            elif right_is_decision:
                right_env_action, right_canonical_action, _right_logprob, right_score_value, right_shape_value = (
                    right_policy.act_from_mask_code(mask_code)
                )
            else:
                right_env_action = right_held_action
                right_skipped += 1

            observation, rewards, dones, _infos = env.step({left_agent: left_env_action, right_agent: right_env_action})
            reward_pair = score_pair_from_rewards(rewards, left_agent, right_agent)
            score_event = bool(np.abs(reward_pair).sum() > 0)
            raw_done = bool(dones.get(left_agent, False) or dones.get(right_agent, False))
            match_score += reward_pair.astype(np.int32)
            match_done = bool(match_score.max() >= int(config.match_reset_score))
            boundary = bool(score_event or raw_done or match_done)
            points += int(score_event)
            steps += 1

            # Update each side's hold state. A streak never starts on (or spans) a scoring/terminal
            # frame, so the frame stack resets cleanly at point/match boundaries, like collect_rollouts.
            if left_is_decision:
                if left_stutter_on and not boundary:
                    skip = sample_skip_length(left_probs, rng)
                    if skip > 0:
                        left_held = skip
                        left_held_action = left_env_action
            else:
                left_held -= 1
                if boundary:
                    left_held = 0
            if right_is_decision:
                if right_stutter_on and not boundary:
                    skip = sample_skip_length(right_probs, rng)
                    if skip > 0:
                        right_held = skip
                        right_held_action = right_env_action
            else:
                right_held -= 1
                if boundary:
                    right_held = 0

            if score_event:
                print(
                    f"[watch] point={points} step={steps} reward={reward_pair.tolist()} "
                    f"match_score={match_score.tolist()}",
                    flush=True,
                )
                # No per-point reset: the frame stack stays continuous across scores within a
                # match (matching how rollouts/BC are now built); it resets only on match reset.

            if args.print_every_steps > 0 and steps % args.print_every_steps == 0:
                elapsed = max(time.time() - started, 1e-6)
                left_skip_pct = 100.0 * left_skipped / max(1, steps)
                right_skip_pct = 100.0 * right_skipped / max(1, steps)
                # A trailing '*' marks a held (reused, not freshly decided) action this step.
                print(
                    f"[watch] step={steps} points={points} fps={steps / elapsed:.1f} "
                    f"score={match_score.tolist()} "
                    f"Lenv={action_text(left_env_action)}{'' if left_is_decision else '*'} "
                    f"Renv={action_text(right_env_action)}{'' if right_is_decision else '*'} "
                    f"Lcan={action_text(left_canonical_action)} Rcan={action_text(right_canonical_action)} "
                    f"Vscore=({left_score_value:.3f},{right_score_value:.3f}) "
                    f"Vshape=({left_shape_value:.3f},{right_shape_value:.3f}) "
                    f"skip%(L/R)=({left_skip_pct:.1f}/{right_skip_pct:.1f})",
                    flush=True,
                )

            if raw_done or match_done:
                resets += 1
                observation, left_agent, right_agent = reset_match(env, left_policy, right_policy)
                print(f"[watch] match reset resets={resets}", flush=True)
                match_score[:] = 0
                left_held = right_held = 0

            if args.step_sleep > 0:
                time.sleep(args.step_sleep)
    except KeyboardInterrupt:
        print("[watch] interrupted by user", flush=True)
    finally:
        for mc in (manual_left, manual_right):
            if mc is not None:
                mc.stop()
        if env is not None:
            env.close()
        elapsed = max(time.time() - started, 1e-6)
        left_skip_pct = 100.0 * left_skipped / max(1, steps)
        right_skip_pct = 100.0 * right_skipped / max(1, steps)
        print(
            f"[watch] finished steps={steps} points={points} resets={resets} "
            f"elapsed={elapsed:.1f}s fps={steps / elapsed:.1f} "
            f"skipped(L/R)={left_skipped}/{right_skipped} "
            f"({left_skip_pct:.1f}%/{right_skip_pct:.1f}%)",
            flush=True,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    add_path_arguments(parser, unity=True)
    parser.add_argument("--left-checkpoint", type=str, default="latest", help="bc_final, latest, or a checkpoint path.")
    parser.add_argument("--right-checkpoint", type=str, default="latest", help="bc_final, latest, or a checkpoint path.")
    parser.add_argument("--unity-build-variant", choices=["Training", "Competition"], default=None)
    parser.add_argument("--worker-id", type=int, default=900)
    parser.add_argument("--base-port", type=int, default=None)
    parser.add_argument("--serve", type=int, default=212)
    parser.add_argument("--initial-score-left", type=int, default=0)
    parser.add_argument("--initial-score-right", type=int, default=0)
    parser.add_argument("--match-reset-score", type=int, default=21)
    parser.add_argument("--policy-device", type=str, default="cpu")
    parser.add_argument("--action-mode", choices=["argmax", "sample"], default="sample")
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument("--step-sleep", type=float, default=0)
    parser.add_argument("--print-every-steps", type=int, default=120)
    parser.add_argument("--max-steps", type=int, default=0, help="0 means unlimited.")
    parser.add_argument("--max-points", type=int, default=0, help="0 means unlimited.")
    parser.add_argument("--max-seconds", type=float, default=0.0, help="0 means unlimited.")
    # Per-side frame-skip ("stutter"). Each side's per-decision probability of holding its action for
    # 1/2/3 frames; all 0 (default) means that side plays clean. >0 on a side enables stutter for it.
    parser.add_argument("--left-skip1", type=float, default=0.0, help="Left side: prob of holding its action 1 frame.")
    parser.add_argument("--left-skip2", type=float, default=0.0, help="Left side: prob of holding its action 2 frames.")
    parser.add_argument("--left-skip3", type=float, default=0.0, help="Left side: prob of holding its action 3 frames.")
    parser.add_argument("--right-skip1", type=float, default=0.0, help="Right side: prob of holding its action 1 frame.")
    parser.add_argument("--right-skip2", type=float, default=0.0, help="Right side: prob of holding its action 2 frames.")
    parser.add_argument("--right-skip3", type=float, default=0.0, help="Right side: prob of holding its action 3 frames.")
    parser.add_argument("--seed", type=int, default=None, help="Seed for the stutter RNG; default is nondeterministic.")
    # Manual (human) control: arrows = move, x/z = rotate. Only one side may be manual at a time.
    parser.add_argument("--left-manual", action="store_true", help="Control the LEFT side by keyboard (arrows + x/z).")
    parser.add_argument("--right-manual", action="store_true", help="Control the RIGHT side by keyboard (arrows + x/z).")
    return parser.parse_args()


def main() -> None:
    watch(parse_args())


if __name__ == "__main__":
    main()
