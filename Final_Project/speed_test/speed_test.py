"""Real-speed (no virtual display) latency test for the Final_Project `latest` policy.

This mirrors CompetitionScripts/Competition.py: the Unity env NEVER waits for the policy. Each
step the policy runs in a background thread and the main loop uses whatever action is currently
available -- if the thread has not finished yet, the PREVIOUS action is reused (a "stale" step).
The only change from the competition driver is that both teams run the real `latest` model
(via TeamLatest) instead of the square-motion stub.

Purpose: verify whether preprocessing + inference together fit inside one Unity step, i.e. how
often the driver is forced to reuse the previous action because the model was too slow.

IMPORTANT: run this from a real graphical desktop terminal, NOT under xvfb / a virtual display,
because we are measuring true rendering + inference speed. Stop PPO training first so the
machine is not saturated.

Example:
    python -m Final_Project.speed_test.speed_test --max-steps 4000
    python -m Final_Project.speed_test.speed_test --device cpu --action-mode argmax --max-seconds 120
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from threading import Lock, Thread
from typing import List, Optional

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch

from Final_Project.config import add_path_arguments, make_config, path_overrides_from_args, resolve_path
from Final_Project.policy_pool import bc_final_checkpoint_path, latest_checkpoint_path
from Final_Project.speed_test.team_latest import TeamLatest
from Final_Project.unity_env import create_unity_env, get_visual_obs, resolve_unity_path


CHECKPOINT_ALIASES = {"bc": "bc_final", "bc_final": "bc_final", "latest": "latest"}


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


class AsyncPolicy:
    """Run a team's policy in a single background thread, exactly like Competition.py.

    A new thread is started only if the previous one has finished, so a slow policy simply
    runs on a subset of frames and the driver keeps reusing the last produced action. We track
    a version counter (incremented on every completion) so the driver can tell, per step,
    whether the action it used is new (fresh) or the same as last step (stale/reused)."""

    def __init__(self, team: TeamLatest, name: str) -> None:
        self.team = team
        self.name = name
        self.lock = Lock()
        self.latest_action = np.array([0, 0, 0], dtype=np.int32)
        self.thread: Optional[Thread] = None
        self.version = 0
        self.completed = 0
        # Only collect stats while True (set after the time-based warmup). The action/version
        # always update so stale detection works during warmup; only the recorded samples wait.
        self.recording = False
        self.latency_s: List[float] = []
        self.preprocess_s: List[float] = []
        self.inference_s: List[float] = []

    def submit(self, observation, reward) -> None:
        if self.thread is not None and self.thread.is_alive():
            return  # still computing the previous action; do not pile up threads

        def run() -> None:
            t0 = time.perf_counter()
            try:
                result = self.team.policy(observation, reward)
            except Exception as exc:  # keep the loop alive, surface the failure
                print(f"[speed_test] {self.name} policy failed: {exc}", flush=True)
                return
            dt = time.perf_counter() - t0
            with self.lock:
                self.latest_action[:] = result
                self.version += 1
                if self.recording:
                    self.completed += 1
                    self.latency_s.append(dt)
                    self.preprocess_s.append(self.team.last_preprocess_s)
                    self.inference_s.append(self.team.last_inference_s)

        self.thread = Thread(target=run, daemon=True)
        self.thread.start()

    def current(self):
        with self.lock:
            return self.latest_action.copy(), self.version


def percentiles(values: List[float]) -> dict:
    if not values:
        return {"n": 0, "mean": 0.0, "p50": 0.0, "p95": 0.0, "max": 0.0}
    arr = np.asarray(values, dtype=np.float64) * 1000.0  # -> milliseconds
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()),
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "max": float(arr.max()),
    }


def report_side(name: str, ap: AsyncPolicy, stale: int, counted: int) -> None:
    lat = percentiles(ap.latency_s)
    pre = percentiles(ap.preprocess_s)
    inf = percentiles(ap.inference_s)
    stale_pct = 100.0 * stale / max(1, counted)
    print(f"[speed_test] {name}:")
    print(f"    policy calls completed = {ap.completed}")
    print(f"    reused-previous-action steps = {stale}/{counted}  ({stale_pct:.1f}%)")
    print(
        f"    policy latency ms: mean={lat['mean']:.2f} p50={lat['p50']:.2f} "
        f"p95={lat['p95']:.2f} max={lat['max']:.2f}"
    )
    print(
        f"    breakdown p50 ms: preprocess={pre['p50']:.2f}  inference={inf['p50']:.2f}",
        flush=True,
    )


def reset_match(env, left: TeamLatest, right: TeamLatest):
    observation = env.reset()
    left.reset()
    right.reset()
    if len(env.agents) < 2:
        raise RuntimeError(f"Expected two agents after reset, got {env.agents}")
    return observation, env.agents[0], env.agents[1]


def run_speed_test(args: argparse.Namespace) -> None:
    config = make_config(
        unity_build_variant=args.unity_build_variant,
        worker_id_start=args.worker_id,
        base_port=args.base_port,
        serve_code=args.serve,
        match_reset_score=args.match_reset_score,
        rollout_policy_device=args.device,
        action_mode=args.action_mode,
        unity_no_graphics=False,  # real rendering: the model needs the camera image
        **path_overrides_from_args(args),
    )
    if args.torch_threads > 0:
        try:
            torch.set_num_threads(int(args.torch_threads))
        except Exception:
            pass

    if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
        print(
            "[speed_test] WARNING: DISPLAY is empty. This test must run on a REAL display, "
            "not xvfb/no-display, or the speed numbers are meaningless. Run it from a desktop "
            "terminal.",
            flush=True,
        )

    left_ckpt = resolve_checkpoint(args.left_checkpoint, config)
    right_ckpt = resolve_checkpoint(args.right_checkpoint, config)
    print("[speed_test] real-speed latency test (NO virtual display)", flush=True)
    print(f"[speed_test] unity={resolve_unity_path(config)}", flush=True)
    print(f"[speed_test] left={left_ckpt} backend={args.left_backend}", flush=True)
    print(f"[speed_test] right={right_ckpt} backend={args.right_backend}", flush=True)
    print(
        f"[speed_test] device={config.rollout_policy_device} action_mode={config.action_mode} "
        f"torch_threads={torch.get_num_threads()} warmup_seconds={args.warmup_seconds:.0f} "
        f"max_seconds={args.max_seconds:.0f}",
        flush=True,
    )

    # Each team sets its own thread count (mirrors what you do in the real TeamX/TeamY, where the
    # competition driver is not editable). torch.set_num_threads is process-global, so both teams
    # passing the same value is fine. Each side picks its own backend (torch or numpy).
    npz_path = resolve_path(args.npz_path) if args.npz_path else None
    left_team = TeamLatest(
        config, left_ckpt, side_id=0, model_id="speed_left",
        torch_threads=args.torch_threads, backend=args.left_backend,
        npz_path=npz_path, numpy_threads=args.numpy_threads,
    )
    right_team = TeamLatest(
        config, right_ckpt, side_id=1, model_id="speed_right",
        torch_threads=args.torch_threads, backend=args.right_backend,
        npz_path=npz_path, numpy_threads=args.numpy_threads,
    )
    left_async = AsyncPolicy(left_team, "left")
    right_async = AsyncPolicy(right_team, "right")

    env = None
    started = time.time()
    steps = 0          # total steps (incl. warmup)
    counted = 0        # measured steps (after warmup)
    left_stale = 0
    right_stale = 0
    prev_lv = -1
    prev_rv = -1
    resets = 0
    measuring = False
    measure_started = None
    try:
        env = create_unity_env(config, env_index=0)
        observation, left_agent, right_agent = reset_match(env, left_team, right_team)
        print(f"[speed_test] agents left={left_agent} right={right_agent}", flush=True)
        print(
            f"[speed_test] discarding first {args.warmup_seconds:.0f}s (warmup), then measuring for "
            f"{max(0.0, args.max_seconds - args.warmup_seconds):.0f}s ...",
            flush=True,
        )
        reward_left = reward_right = 0.0

        while True:
            now = time.time()
            if args.max_seconds > 0 and now - started >= args.max_seconds:
                break
            if args.max_steps > 0 and steps >= args.max_steps:
                break
            if not env.agents:
                observation, left_agent, right_agent = reset_match(env, left_team, right_team)
                resets += 1
                continue

            # Flip from warmup into measurement once warmup_seconds have elapsed. This drops the
            # Unity startup / first valid camera frames / first-inference warmup from ALL stats.
            if not measuring and (now - started) >= args.warmup_seconds:
                measuring = True
                measure_started = now
                left_async.recording = True
                right_async.recording = True
                print(f"[speed_test] warmup done at {now - started:.1f}s; measuring now.", flush=True)

            raw = get_visual_obs(observation[left_agent])
            if raw is None:
                raise RuntimeError("Unity observation has no visual observation.")
            raw = np.asarray(raw).copy()  # detach from the reused mlagents buffer for the thread

            left_action, lv = left_async.current()
            left_async.submit(raw, reward_left)
            right_action, rv = right_async.current()
            right_async.submit(raw, reward_right)

            # A step is "stale" when the action version did not advance since the previous step,
            # i.e. the policy had not produced a new action and we reused the previous one.
            if measuring:
                counted += 1
                if lv == prev_lv:
                    left_stale += 1
                if rv == prev_rv:
                    right_stale += 1
            prev_lv, prev_rv = lv, rv

            actions = {left_agent: left_action, right_agent: right_action}
            observation, reward, done, info = env.step(actions)
            reward_left = float(reward.get(left_agent, 0.0))
            reward_right = float(reward.get(right_agent, 0.0))
            steps += 1

            if args.print_every > 0 and steps % args.print_every == 0:
                phase = "measure" if measuring else "warmup"
                fps = steps / max(now - started, 1e-6)
                print(
                    f"[speed_test] [{phase}] step={steps} t={now - started:.0f}s env_fps={fps:.1f} "
                    f"left_reuse={100.0 * left_stale / max(1, counted):.1f}% "
                    f"right_reuse={100.0 * right_stale / max(1, counted):.1f}%",
                    flush=True,
                )
    except KeyboardInterrupt:
        print("[speed_test] interrupted by user", flush=True)
    finally:
        if env is not None:
            env.close()

    measure_elapsed = max((time.time() - measure_started) if measure_started else 0.0, 1e-6)
    env_fps = counted / measure_elapsed
    step_period_ms = 1000.0 / max(env_fps, 1e-6)
    print("\n[speed_test] ===================== RESULTS =====================", flush=True)
    print(
        f"[speed_test] total_steps={steps} resets={resets} total_elapsed={time.time() - started:.1f}s "
        f"(warmup {args.warmup_seconds:.0f}s discarded)",
        flush=True,
    )
    print(
        f"[speed_test] MEASURED window: steps={counted} elapsed={measure_elapsed:.1f}s "
        f"env_fps={env_fps:.1f}  (env step period = {step_period_ms:.2f} ms)",
        flush=True,
    )
    report_side("LEFT (instrumented model)", left_async, left_stale, counted)
    report_side("RIGHT (model)", right_async, right_stale, counted)

    # Verdict from the instrumented (left) side.
    lat = percentiles(left_async.latency_s)
    left_pct = 100.0 * left_stale / max(1, counted)
    print("\n[speed_test] verdict:", flush=True)
    print(
        f"[speed_test]   policy p50 latency = {lat['p50']:.2f} ms vs env step period "
        f"= {step_period_ms:.2f} ms",
        flush=True,
    )
    if left_pct < 2.0:
        print(
            f"[speed_test]   OK: the model keeps up -- only {left_pct:.1f}% of steps reused the "
            "previous action.",
            flush=True,
        )
    elif left_pct < 20.0:
        print(
            f"[speed_test]   MARGINAL: {left_pct:.1f}% of steps reused the previous action; "
            "preprocessing+inference occasionally overruns one Unity step.",
            flush=True,
        )
    else:
        print(
            f"[speed_test]   SLOW: {left_pct:.1f}% of steps reused the previous action -- the "
            "model lags the env; consider a faster device or lighter preprocessing.",
            flush=True,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    add_path_arguments(parser, unity=True)
    parser.add_argument("--left-checkpoint", type=str, default="latest", help="latest, bc_final, or a path.")
    parser.add_argument("--right-checkpoint", type=str, default="latest", help="latest, bc_final, or a path.")
    parser.add_argument(
        "--npz-path",
        type=str,
        default=None,
        help="NumPy weights (default: OUTPUT_DIR/speed_test/latest_numpy.npz).",
    )
    parser.add_argument("--unity-build-variant", choices=["Training", "Competition"], default="Training")
    parser.add_argument("--device", type=str, default="cpu", help="cpu, cuda, or auto (torch backend only).")
    parser.add_argument("--left-backend", choices=["torch", "numpy"], default="numpy", help="Inference backend for the left side.")
    parser.add_argument("--right-backend", choices=["torch", "numpy"], default="torch", help="Inference backend for the right side.")
    parser.add_argument("--numpy-threads", type=int, default=4, help="Fixed BLAS threads for the numpy backend (1=most-controlled but slow; 4 fits the budget).")
    parser.add_argument("--action-mode", choices=["sample", "argmax"], default="sample")
    parser.add_argument("--torch-threads", type=int, default=2, help="0 = leave torch default.")
    parser.add_argument("--worker-id", type=int, default=950, help="Distinct from training envs to avoid clashes.")
    parser.add_argument("--base-port", type=int, default=5005)
    parser.add_argument("--serve", type=int, default=212)
    parser.add_argument("--match-reset-score", type=int, default=21)
    parser.add_argument(
        "--warmup-seconds",
        type=float,
        default=20.0,
        help="Initial seconds discarded from ALL stats (Unity startup / first frames / inference warmup).",
    )
    parser.add_argument("--print-every", type=int, default=500)
    parser.add_argument("--max-seconds", type=float, default=60.0, help="Total run length; 0 = unlimited.")
    parser.add_argument("--max-steps", type=int, default=0, help="Optional step cap; 0 = unlimited (time governs).")
    return parser.parse_args()


def main() -> None:
    run_speed_test(parse_args())


if __name__ == "__main__":
    main()
