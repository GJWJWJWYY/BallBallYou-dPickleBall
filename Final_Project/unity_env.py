"""Unity environment helpers for Final_Project."""

from __future__ import annotations

import os
import sys
from typing import Dict

import numpy as np

from .config import Config, WORKSPACE_ROOT, resolve_path
from .preprocess import crop_rgb


def auto_detect_unity_build(config: Config) -> str | None:
    variants = [config.unity_build_variant]
    fallback = "Competition" if config.unity_build_variant == "Training" else "Training"
    variants.append(fallback)
    candidates = []
    for variant in variants:
        if sys.platform.startswith("linux"):
            candidates.append(WORKSPACE_ROOT / "dPickleball BuildFiles" / variant / "Linux" / "dp.x86_64")
        elif sys.platform.startswith("win"):
            candidates.append(WORKSPACE_ROOT / "dPickleball BuildFiles" / variant / "Windows" / "dp.exe")
        elif sys.platform == "darwin":
            candidates.append(WORKSPACE_ROOT / "dPickleball BuildFiles" / variant / "Mac" / "Mac.app")
    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    return None


def resolve_unity_path(config: Config) -> str:
    if config.unity_env_path:
        path = resolve_path(config.unity_env_path)
        if not path.exists():
            raise FileNotFoundError(f"Unity path does not exist: {path}")
        return str(path)
    detected = auto_detect_unity_build(config)
    if detected is None:
        raise FileNotFoundError(
            "Could not auto-detect a Unity build in the repository. Pass --unity-env-path "
            "or set DPICKLEBALL_UNITY_PATH to the external executable/app."
        )
    return detected


def get_visual_obs(agent_obs: object) -> np.ndarray | None:
    if isinstance(agent_obs, dict):
        obs_list = agent_obs.get("observation", [])
    else:
        obs_list = agent_obs
    if isinstance(obs_list, np.ndarray):
        obs_list = [obs_list]
    for obs in obs_list:
        if isinstance(obs, np.ndarray) and obs.ndim >= 2:
            return obs
    return None


def create_unity_env(config: Config, env_index: int):
    # ml-agents' `mlagents_envs.envs` package runs `for key in default_registry` at import time,
    # which fetches a remote example-environment manifest over the network (urlopen, 30s timeout).
    # We never use that registry, but when the remote is slow/unreachable the fetch times out and
    # kills env creation (and the whole rollout iteration). Neutralize the network call so the
    # import below works fully offline. Done before importing mlagents_envs.envs so it takes effect.
    try:
        from mlagents_envs.registry.unity_env_registry import UnityEnvRegistry

        UnityEnvRegistry._load_all_manifests = lambda self: None
    except Exception:
        pass

    from mlagents_envs.environment import UnityEnvironment
    from mlagents_envs.envs.custom_side_channel import CustomDataChannel, StringSideChannel
    from mlagents_envs.envs.unity_parallel_env import UnityParallelEnv

    string_channel = StringSideChannel()
    custom_channel = CustomDataChannel()
    custom_channel.send_data(
        serve=int(config.serve_code),
        p1=int(config.initial_score_left),
        p2=int(config.initial_score_right),
    )
    unity_env = UnityEnvironment(
        file_name=resolve_unity_path(config),
        worker_id=int(config.worker_id_start) + int(env_index),
        base_port=int(config.base_port),
        side_channels=[string_channel, custom_channel],
        no_graphics=bool(config.unity_no_graphics),
        # mlagents defaults to 60s; the slowest of 16 simultaneously-booting instances can exceed
        # that when the previous round's multi-GB writes are still flushing to disk.
        timeout_wait=int(getattr(config, "unity_timeout_wait", 180)),
        additional_args=["-logFile", os.devnull],
    )
    return UnityParallelEnv(unity_env)


def crop_shared_observation(observation: Dict[str, object], agent_id: str, config: Config) -> np.ndarray:
    shared_obs = get_visual_obs(observation[agent_id])
    if shared_obs is None:
        raise RuntimeError("Unity observation has no visual observation.")
    return crop_rgb(shared_obs, config.unity_crop_box)
