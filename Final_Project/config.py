"""Shared configuration for the independent Final_Project training stack."""

from __future__ import annotations

import os
from argparse import ArgumentParser, Namespace
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


PROJECT_DIR = Path(__file__).resolve().parent
WORKSPACE_ROOT = PROJECT_DIR.parent

DATA_DIR_ENV = "DPICKLEBALL_DATA_DIR"
OUTPUT_DIR_ENV = "DPICKLEBALL_OUTPUT_DIR"
UNITY_PATH_ENV = "DPICKLEBALL_UNITY_PATH"

DEFAULT_DATA_DIR = "Human-generated_Data_and_Management/MAN_MADE_DATA"
DEFAULT_OUTPUT_DIR = "Final_Project/outputs"
_OUTPUT_SUBDIRS = {
    "cache_dir": "cache",
    "rollout_dir": "rollouts",
    "diagnostics_dir": "diagnostics",
    "checkpoint_dir": "checkpoints",
    "model_pool_dir": "model_pool",
    "metrics_dir": "metrics",
}


def _env_path(name: str, default: str | None = None) -> str | None:
    value = os.environ.get(name)
    return value if value else default


def _default_output_dir() -> str:
    return str(_env_path(OUTPUT_DIR_ENV, DEFAULT_OUTPUT_DIR))


def _default_output_subdir(name: str) -> str:
    return str(Path(_default_output_dir()) / name)


@dataclass
class Config:
    # Data and outputs.
    human_data_dir: str = field(default_factory=lambda: str(_env_path(DATA_DIR_ENV, DEFAULT_DATA_DIR)))
    output_dir: str = field(default_factory=_default_output_dir)
    cache_dir: str = field(default_factory=lambda: _default_output_subdir("cache"))
    rollout_dir: str = field(default_factory=lambda: _default_output_subdir("rollouts"))
    diagnostics_dir: str = field(default_factory=lambda: _default_output_subdir("diagnostics"))
    checkpoint_dir: str = field(default_factory=lambda: _default_output_subdir("checkpoints"))
    model_pool_dir: str = field(default_factory=lambda: _default_output_subdir("model_pool"))
    metrics_dir: str = field(default_factory=lambda: _default_output_subdir("metrics"))

    # Image geometry and preprocessing.
    frame_height: int = 51
    frame_width: int = 131
    stack_size: int = 32
    unity_crop_box: List[int] = field(default_factory=lambda: [18, 25, 149, 76])
    cache_version: str = "signed-mask-v1"

    # Model.
    impala_channels: List[int] = field(default_factory=lambda: [32, 64, 64])
    hidden_dim: int = 512

    # Optimization.
    seed: int = 42
    device: str = "auto"
    learning_rate: float = 1.5e-4
    adam_eps: float = 1e-5
    max_grad_norm: float = 0.5
    batch_size: int = 256
    num_workers: int = 8

    # Behavior cloning.
    bc_epochs: int = 3
    bc_max_steps: int = 0
    bc_save_every: int = 1000
    bc_log_every: int = 50
    bc_train_value_heads: bool = True
    bc_value_coef: float = 0.25
    # Imitate only the rallies (points) that the trained side actually won.
    bc_winners_only_actor: bool = True
    # Hold out a validation split; the best validation action accuracy becomes latest.pt.
    bc_val_fraction: float = 0.1
    bc_eval_every: int = 200

    # PPO.
    total_updates: int = 10
    update_epochs: int = 4
    num_minibatches: int = 4
    recompute_gae_each_iteration: bool = True
    resume_ppo_optimizer: bool = True
    # Keep only the most recent N per-iteration ppo_*_step_*.pt in checkpoints/ (latest.pt and
    # bc_final.pt are always kept; the model pool keeps its own opponent copies). 0 = keep all.
    ppo_checkpoint_keep: int = 5
    clip_coef: float = 0.15    # Clip ratio for PPO policy loss (new policy vs old ones). The latest pool runs used 0.1.
    clip_vloss: bool = True
    ent_coef: float = 0.0107 # Manual entropy bonus (auto-tuning off). The latest pool runs used 0.012; nudged down slightly.
    vf_coef: float = 0.5
    target_kl: float = 0.03
    norm_adv: bool = True
    # Normalize each critic stream's advantage to unit std before summing them, so a
    # dense shape stream cannot drown out the sparse score stream by sheer scale.
    norm_adv_separately: bool = True
    ppo_shape_adv_weight: float = 1.0
    score_gamma: float = 0.997
    score_gae_lambda: float = 0.95
    shape_gamma: float = 0.985
    shape_gae_lambda: float = 0.90

    # PPO "initial" stage stabilization (only applied when stage == "initial").
    ppo_initial_learning_rate: float = 1.0e-4
    ppo_initial_lr_warmup_updates: int = 5
    ppo_initial_update_epochs: int = 2
    ppo_initial_target_kl: float = 0.02
    ppo_kl_early_stop_per_minibatch: bool = True
    ent_coef_start: float = 0.05
    ent_coef_end: float = 0.01
    kl_to_bc_coef_start: float = 1.0
    kl_to_bc_coef_end: float = 0.0
    ppo_anneal_updates: int = 50
    value_warmup_steps: int = 200
    value_warmup_lr: float = 1.0e-3

    # Adaptive entropy coefficient (entropy targeting, SAC-style automatic temperature).
    # When ent_coef_auto is True, the entropy coefficient is auto-tuned once per PPO
    # iteration so the mean policy entropy is driven toward ent_coef_target_entropy, while
    # staying inside [ent_coef_min, ent_coef_max] and starting from ent_coef_auto_init. The
    # controller value persists across resumes. When False (default) ent_coef behaves exactly
    # as before (initial-stage anneal / pool-stage constant) and nothing else changes.
    # ent_coef_target_entropy is the entropy to HOLD, so it is set to the current model's
    # observed entropy (~2.43 in recent pool runs) to maintain it; lower it only if you
    # deliberately want a less random policy. ent_coef_adjust_rate is small so each big
    # sampling round only nudges the coefficient gently.
    ent_coef_auto: bool = False
    ent_coef_auto_init: float = 0.011
    ent_coef_min: float = 0.005
    ent_coef_max: float = 0.03
    ent_coef_target_entropy: float = 2.43
    ent_coef_adjust_rate: float = 0.0005

    # Shape reward: sparse cross-net impulse.
    shape_reward_value: float = 0.5
    shape_side_mode: str = "ball_only"
    ball_side_ratio: float = 0.80
    shape_min_source_frames: int = 15
    shape_min_target_frames: int = 25
    shape_max_gap_frames: int = 5

    # Shape reward: dense per-side terms (universal across stages). All computed in the
    # agent's own canonical left-view defensive region of width shape_region_width.
    shape_dense_enabled: bool = True
    shape_region_width: int = 65
    shape_hit_reward: float = 0.2
    shape_hit_contact_pixels: float = 1.0
    shape_distance_reward_max: float = 0.2
    shape_distance_max_pixels: float = 65.0
    shape_potential_scale: float = 0.3
    shape_miss_penalty_per_pixel: float = 0.025
    shape_miss_penalty_cap: float = 0.5
    # Frames to look ahead after a contact to confirm the ball was actually returned (+x).
    shape_hit_lookahead_frames: int = 5

    # Unity rollout.
    unity_env_path: Optional[str] = field(default_factory=lambda: _env_path(UNITY_PATH_ENV))
    unity_build_variant: str = "Training"
    unity_no_graphics: bool = False
    # Seconds to wait for a Unity instance's gRPC handshake at env creation. mlagents defaults to
    # 60, which the slowest of 16 simultaneously-booting instances can exceed when the previous
    # (multi-GB) round's disk writes are still flushing -- seen as UnityTimeOutException killing
    # the whole iteration. 180 gives the stragglers room without hiding real failures for long.
    unity_timeout_wait: int = 180
    base_port: int = 5005
    worker_id_start: int = 0
    rollout_worker_threads: int = 1
    serve_code: int = 213
    initial_score_left: int = 0
    initial_score_right: int = 0
    match_reset_score: int = 21
    collect_seconds: float = 300.0
    num_envs: int = 8
    rollout_policy_device: str = "cuda"
    rollout_checkpoint_path: Optional[str] = None
    action_mode: str = "sample"
    save_incomplete_diagnostics: bool = True
    export_rollout_pngs: bool = False
    # Keep only the most recent N collect_* runs' frame arrays; older runs keep their .json
    # metadata (so total frame counts stay queryable) but lose the heavy .npy frames. 0 = keep all.
    rollout_keep_runs: int = 10

    # Model-pool opponent sampling (pool stage). By default the historical opponent is drawn
    # uniformly from the whole pool. When pool_recency_weighting is True, weights ramp linearly
    # by recency rank so the newest checkpoint has weight 1.0 and the oldest has
    # pool_recency_min_weight: recent opponents are picked more often (a harder curriculum), but
    # every past model keeps a strictly positive probability and is never excluded. min_weight in
    # (0, 1]; 1.0 == uniform, smaller == stronger recency bias (keep it well above 0).
    pool_recency_weighting: bool = True
    pool_recency_min_weight: float = 0.2

    # Rollout "stutter" augmentation (frame-skip robustness). When enabled, during collection the
    # LEARNER side (the `latest` model) occasionally reuses its previous action for 1/2/3 frames,
    # and those held frames are NOT saved -- so its frame stack develops the exact gaps + repeated
    # action it will face when the competition driver is too slow and falls back to the previous
    # action. The opponent always acts in real time. For each skip length the per-MATCH probability
    # is drawn from its [min, max] range (so different matches stutter at different rates -> diverse
    # data; the rate of a match is itself random). Disabled by default; nothing changes when off.
    rollout_stutter_enabled: bool = True
    rollout_stutter_skip1_prob_range: List[float] = field(default_factory=lambda: [0.0, 0.30])
    rollout_stutter_skip2_prob_range: List[float] = field(default_factory=lambda: [0.0, 0.10])
    rollout_stutter_skip3_prob_range: List[float] = field(default_factory=lambda: [0.0, 0.02])
    # When stutter is enabled, exactly this many envs (chosen uniformly at random each rollout from
    # the envs NOT selected for self-play below) play FULLY clean (no stutter), so the pool-opponent
    # data keeps a zero-delay anchor. A FIXED count -- not a per-env probability -- keeps the
    # clean/stutter split constant round-to-round (low metric variance) while which envs are clean
    # still rotates. 0 = every pool env stutters; >= the number of pool envs = all of them clean.
    # Only has an effect when rollout_stutter_enabled is True.
    rollout_stutter_clean_env_count: int = 8

    # Latest-vs-latest self-play (pool stage only). Exactly this many envs (chosen uniformly at
    # random each rollout, consistently across workers from (seed, run_nonce)) play latest vs latest
    # with BOTH sides trained: the same frames yield two training perspectives (more samples per
    # round) against the strongest available opponent. These envs always run FULLY clean -- stutter
    # would drop held frames and thereby discard the real-time side's data too -- so they double as
    # zero-delay data. The remaining envs keep the usual latest-vs-pool-opponent setup (with stutter
    # and the clean count above). 0 = disabled (previous behavior, nothing else changes).
    rollout_selfplay_env_count: int = 2

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def resolve_path(path: str | Path) -> Path:
    path = Path(os.path.expandvars(str(path))).expanduser()
    if path.is_absolute():
        return path
    return WORKSPACE_ROOT / path


def add_path_arguments(
    parser: ArgumentParser,
    *,
    data: bool = False,
    output: bool = True,
    unity: bool = False,
) -> None:
    """Add consistent external-path overrides to a command-line parser.

    Environment variables remain the fallback when the corresponding flag is omitted.
    """
    if data:
        parser.add_argument(
            "--data-dir",
            type=str,
            default=None,
            help=f"Human .npy data directory (env: {DATA_DIR_ENV}).",
        )
    if output:
        parser.add_argument(
            "--output-dir",
            type=str,
            default=None,
            help=f"Root for caches, rollouts, checkpoints, and logs (env: {OUTPUT_DIR_ENV}).",
        )
    if unity:
        parser.add_argument(
            "--unity-env-path",
            type=str,
            default=None,
            help=f"Unity executable/app path (env: {UNITY_PATH_ENV}).",
        )


def path_overrides_from_args(args: Namespace) -> Dict[str, Optional[str]]:
    """Translate shared CLI path flags into :func:`make_config` overrides."""
    return {
        "human_data_dir": getattr(args, "data_dir", None),
        "output_dir": getattr(args, "output_dir", None),
        "unity_env_path": getattr(args, "unity_env_path", None),
    }


def ensure_output_dirs(config: Config) -> None:
    for raw in (
        config.output_dir,
        config.cache_dir,
        config.rollout_dir,
        config.diagnostics_dir,
        config.checkpoint_dir,
        config.model_pool_dir,
        config.metrics_dir,
    ):
        resolve_path(raw).mkdir(parents=True, exist_ok=True)


def make_config(**overrides: Any) -> Config:
    config = Config()
    output_dir = overrides.get("output_dir")
    if output_dir is not None:
        # A single output-root override must keep every generated artifact together. Individual
        # subdirectory overrides remain available for internal/tests and take precedence.
        config.output_dir = str(output_dir)
        for field_name, child_name in _OUTPUT_SUBDIRS.items():
            if overrides.get(field_name) is None:
                setattr(config, field_name, str(Path(str(output_dir)) / child_name))
    for key, value in overrides.items():
        if value is not None and hasattr(config, key):
            setattr(config, key, value)
    ensure_output_dirs(config)
    return config


def config_from_checkpoint_dict(data: Dict[str, Any]) -> Config:
    saved = data.get("config", {})
    if not isinstance(saved, dict):
        saved = {}
    allowed = {field.name for field in Config.__dataclass_fields__.values()}
    values = {key: value for key, value in saved.items() if key in allowed}
    return make_config(**values)
