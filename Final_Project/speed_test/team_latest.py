"""Competition-style policy wrapper that runs the Final_Project `latest` model.

Mirrors CompetitionScripts/teamX.py: it exposes ``policy(observation, reward)`` that takes ONE
raw Unity visual observation for the current step and returns an env action ``np.int32[3]``.
Internally it runs the EXACT Final_Project inference path by reusing ``PolicyRunner``:

    raw obs -> crop to 51x131 -> signed mask code -> 32-frame stack (canonical per side) -> model

so the preprocessing and frame stacking match training byte-for-byte. Each call records its
wall-clock cost, split into preprocessing vs. model inference, so the speed test can report
exactly where the time goes (the question is whether preprocessing + inference together fit
inside one Unity step, or whether the async driver has to reuse the previous action).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch

from Final_Project.collect_rollouts import PolicyRunner
from Final_Project.preprocess import crop_rgb, signed_mask_code


class TeamLatest:
    """Wrap a PolicyRunner so it can be driven exactly like a CompetitionScripts team."""

    def __init__(
        self,
        config,
        checkpoint_path,
        side_id: int,
        model_id: str = "latest",
        torch_threads: int = 0,
        backend: str = "torch",
        npz_path=None,
        numpy_threads: int = 4,
    ) -> None:
        # The team sets its own CPU thread count. This is a PROCESS-GLOBAL torch setting, so it
        # works from inside a team class even when the competition driver (Competition.py) cannot
        # be edited -- put the same call in your real TeamX/TeamY.__init__. Capping it prevents
        # two concurrent models from each grabbing all cores and thrashing the scheduler.
        if int(torch_threads) > 0:
            torch.set_num_threads(int(torch_threads))
        self.config = config
        self.side_id = int(side_id)
        self.backend = str(backend)
        if self.backend == "numpy":
            # Pure-NumPy fixed-thread forward: no torch thread pool or GPU; controlled latency.
            from Final_Project.speed_test.numpy_infer import NumpyRunner, ensure_npz

            self.runner = NumpyRunner(
                config, ensure_npz(npz_path, config),
                side_id=self.side_id, blas_threads=int(numpy_threads),
            )
        else:
            # PolicyRunner owns the torch model, device, frame-stack deque and canonical mirroring.
            self.runner = PolicyRunner(config, checkpoint_path, side_id=self.side_id, model_id=model_id)
        self.crop_box = config.unity_crop_box
        # Timing of the most recent policy() call (seconds), filled in every call.
        self.last_preprocess_s = 0.0
        self.last_inference_s = 0.0

    def reset(self) -> None:
        self.runner.reset()

    def policy(self, observation, reward) -> np.ndarray:
        # 1) preprocessing: raw (3,84,168)/(84,168,3) -> 51x131 uint8 -> signed mask code.
        t0 = time.perf_counter()
        frame = crop_rgb(observation, self.crop_box)
        mask_code = signed_mask_code(frame)
        t1 = time.perf_counter()
        # 2) inference: frame stack + forward + action sampling (PolicyRunner mirrors per side).
        env_action, *_ = self.runner.act_from_mask_code(mask_code)
        t2 = time.perf_counter()
        self.last_preprocess_s = t1 - t0
        self.last_inference_s = t2 - t1
        return np.asarray(env_action, dtype=np.int32)
