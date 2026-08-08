"""Run one visible Unity game with competition-aligned timing (V11 submission phase).

watch.py computes each frame's actions before calling env.step, so actions are submitted after
preprocessing and inference. The competition driver instead submits the action computed from the
previous frame immediately, then performs preprocessing and inference while Unity continues
simulating. This phase difference changes when each action takes effect.

This viewer reproduces the competition world for policy-controlled sides: it submits the
PREVIOUS decision's actions immediately on frame receipt and runs preprocessing + inference
AFTER env.step. A manual (keyboard) side instead reads the keys at the last moment before
submission so keyboard input remains responsive. Use this script to preview checkpoints with
Competition.py timing; watch.py remains the late-phase viewer.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from Final_Project.collect_rollouts import PolicyRunner, sample_skip_length
from Final_Project.config import add_path_arguments, make_config, path_overrides_from_args
from Final_Project.preprocess import signed_mask_code
from Final_Project.unity_env import create_unity_env, crop_shared_observation, resolve_unity_path
from Final_Project.watch import (
    ManualController,
    action_text,
    fixed_stutter_probs,
    reset_match,
    resolve_checkpoint,
    score_pair_from_rewards,
    should_stop,
)


def print_header(args: argparse.Namespace, config, left_checkpoint: Path, right_checkpoint: Path) -> None:
    print("[watch_up] visible Unity self-play, COMPETITION-ALIGNED timing (submit-first / V11 phase)", flush=True)
    print(f"[watch_up] unity={resolve_unity_path(config)}", flush=True)
    print(f"[watch_up] left_checkpoint={left_checkpoint}", flush=True)
    print(f"[watch_up] right_checkpoint={right_checkpoint}", flush=True)
    print(
        f"[watch_up] policy_device={config.rollout_policy_device} action_mode={config.action_mode} "
        f"serve={config.serve_code} worker_id={config.worker_id_start}",
        flush=True,
    )
    if args.step_sleep > 0:
        print(
            "[watch_up] WARNING: --step-sleep delays the next submission, which breaks the "
            "competition phase alignment this script exists for. Viewing convenience only.",
            flush=True,
        )
    if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
        print(
            "[watch_up] DISPLAY is empty. If you want to watch the Unity window, run this from a graphical "
            "desktop terminal instead of xvfb/no-display.",
            flush=True,
        )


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

    # Manual (human keyboard) control -- same rules as watch.py: only ONE side may be manual.
    left_manual = bool(args.left_manual)
    right_manual = bool(args.right_manual)
    if left_manual and right_manual:
        raise SystemExit(
            "[watch_up] only one side can be manual at a time (one human, one keyboard). "
            "Pass just --left-manual OR --right-manual."
        )
    manual_left = ManualController() if left_manual else None
    manual_right = ManualController() if right_manual else None
    for side, mc in (("left", manual_left), ("right", manual_right)):
        if mc is not None:
            try:
                mc.start()
                print(f"[watch_up] {side} = MANUAL ({ManualController.CONTROLS})", flush=True)
            except Exception as exc:
                print(f"[watch_up] WARNING: could not start keyboard listener for {side} manual: {exc}", flush=True)

    rng = np.random.default_rng(args.seed)
    left_probs = fixed_stutter_probs(args.left_skip1, args.left_skip2, args.left_skip3)
    right_probs = fixed_stutter_probs(args.right_skip1, args.right_skip2, args.right_skip3)
    left_stutter_on = sum(left_probs) > 0.0 and not left_manual
    right_stutter_on = sum(right_probs) > 0.0 and not right_manual
    print(
        f"[watch_up] left_stutter={'on' if left_stutter_on else 'off'} skip1/2/3="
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
    # The actions the NEXT env.step will submit. Zeros before the first decision lands, and
    # carried over across match resets -- exactly like the competition driver's shared action
    # variable, which persists across points until the worker's next inference replaces it.
    left_env_action = np.zeros(3, dtype=np.int32)
    right_env_action = np.zeros(3, dtype=np.int32)
    # Whether the action about to be submitted is a held reuse (for the '*' marker in logs).
    left_submitted_held = False
    right_submitted_held = False
    # Last-known decision outputs, kept so logging during held frames still has values to show.
    left_canonical_action = np.zeros(3, dtype=np.int16)
    right_canonical_action = np.zeros(3, dtype=np.int16)
    left_score_value = right_score_value = 0.0
    left_shape_value = right_shape_value = 0.0

    try:
        left_policy = PolicyRunner(config, left_checkpoint, side_id=0, model_id="watch_up_left")
        right_policy = PolicyRunner(config, right_checkpoint, side_id=1, model_id="watch_up_right")
        env = create_unity_env(config, env_index=0)
        observation, left_agent, right_agent = reset_match(env, left_policy, right_policy)
        print(f"[watch_up] agents left={left_agent} right={right_agent}", flush=True)

        while not should_stop(started, steps, points, args):
            if not env.agents:
                observation, left_agent, right_agent = reset_match(env, left_policy, right_policy)
                match_score[:] = 0
                left_held = right_held = 0
                left_submitted_held = right_submitted_held = False
                resets += 1
                print(f"[watch_up] reset after empty agent list resets={resets}", flush=True)
                continue

            # Cheap slicing only, then SUBMIT the previous decision's actions immediately (early
            # phase, like the competition driver); all expensive work runs after env.step.
            frame = crop_shared_observation(observation, left_agent, config)
            if left_manual:
                left_env_action = manual_left.env_action()
                left_canonical_action = left_env_action  # show the human's action in the log
            if right_manual:
                right_env_action = manual_right.env_action()
                right_canonical_action = right_env_action
            observation, rewards, dones, _infos = env.step(
                {left_agent: left_env_action, right_agent: right_env_action}
            )

            reward_pair = score_pair_from_rewards(rewards, left_agent, right_agent)
            score_event = bool(np.abs(reward_pair).sum() > 0)
            raw_done = bool(dones.get(left_agent, False) or dones.get(right_agent, False))
            match_score += reward_pair.astype(np.int32)
            match_done = bool(match_score.max() >= int(config.match_reset_score))
            points += int(score_event)
            steps += 1

            if score_event:
                print(
                    f"[watch_up] point={points} step={steps} reward={reward_pair.tolist()} "
                    f"match_score={match_score.tolist()}",
                    flush=True,
                )
                # No per-point reset: the frame stack stays continuous across scores within a
                # match; it resets only on match reset.

            if args.print_every_steps > 0 and steps % args.print_every_steps == 0:
                elapsed = max(time.time() - started, 1e-6)
                left_skip_pct = 100.0 * left_skipped / max(1, steps)
                right_skip_pct = 100.0 * right_skipped / max(1, steps)
                # Lenv/Renv are the actions JUST submitted (computed from the previous frame);
                # a trailing '*' marks a held (reused, not freshly decided) action.
                print(
                    f"[watch_up] step={steps} points={points} fps={steps / elapsed:.1f} "
                    f"score={match_score.tolist()} "
                    f"Lenv={action_text(left_env_action)}{'*' if left_submitted_held else ''} "
                    f"Renv={action_text(right_env_action)}{'*' if right_submitted_held else ''} "
                    f"Lcan={action_text(left_canonical_action)} Rcan={action_text(right_canonical_action)} "
                    f"Vscore=({left_score_value:.3f},{right_score_value:.3f}) "
                    f"Vshape=({left_shape_value:.3f},{right_shape_value:.3f}) "
                    f"skip%(L/R)=({left_skip_pct:.1f}/{right_skip_pct:.1f})",
                    flush=True,
                )

            if raw_done or match_done:
                resets += 1
                observation, left_agent, right_agent = reset_match(env, left_policy, right_policy)
                print(f"[watch_up] match reset resets={resets}", flush=True)
                match_score[:] = 0
                left_held = right_held = 0
                left_submitted_held = right_submitted_held = False
                # The frame grabbed above belongs to the finished match; decide fresh next loop.
                continue
            if score_event:
                # Never let a stutter streak span a point boundary (the next frames are a serve).
                left_held = right_held = 0

            # Compute the NEXT submission's actions from this frame (they act one frame later,
            # exactly like the competition). A held side reuses its previous action and skips its
            # policy call, so its frame deque gaps exactly like the real competition driver.
            mask_code = signed_mask_code(frame)
            if not left_manual:
                if left_held > 0:
                    left_held -= 1
                    left_skipped += 1
                    left_env_action = left_held_action
                    left_submitted_held = True
                else:
                    (
                        left_env_action,
                        left_canonical_action,
                        _left_logprob,
                        left_score_value,
                        left_shape_value,
                    ) = left_policy.act_from_mask_code(mask_code)
                    left_submitted_held = False
                    if left_stutter_on and not score_event:
                        skip = sample_skip_length(left_probs, rng)
                        if skip > 0:
                            left_held = skip
                            left_held_action = left_env_action
            if not right_manual:
                if right_held > 0:
                    right_held -= 1
                    right_skipped += 1
                    right_env_action = right_held_action
                    right_submitted_held = True
                else:
                    (
                        right_env_action,
                        right_canonical_action,
                        _right_logprob,
                        right_score_value,
                        right_shape_value,
                    ) = right_policy.act_from_mask_code(mask_code)
                    right_submitted_held = False
                    if right_stutter_on and not score_event:
                        skip = sample_skip_length(right_probs, rng)
                        if skip > 0:
                            right_held = skip
                            right_held_action = right_env_action

            if args.step_sleep > 0:
                time.sleep(args.step_sleep)
    except KeyboardInterrupt:
        print("[watch_up] interrupted by user", flush=True)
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
            f"[watch_up] finished steps={steps} points={points} resets={resets} "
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
