"""CleanRL-style PPO training for Final_Project.

Implementation lineage and third-party license notices are recorded in the repository NOTICE.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from torch.utils.data import DataLoader

from Final_Project.collect_rollouts import run_collection
from Final_Project.config import Config, add_path_arguments, make_config, path_overrides_from_args, resolve_path
from Final_Project.model import Agent, categorical_kl, resolve_device
from Final_Project.policy_pool import (
    bc_final_checkpoint_path,
    latest_checkpoint_path,
    list_model_pool,
    load_checkpoint,
    load_training_state,
    prune_step_checkpoints,
    register_checkpoint,
    save_checkpoint,
)
from Final_Project.ppo_buffer import PPORolloutDataset, create_fake_rollout, discover_latest_rollout_files


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def write_jsonl(path: Path, row: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def normalize_advantage(adv: torch.Tensor) -> torch.Tensor:
    return (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)


def linear_anneal(start: float, end: float, progress: float) -> float:
    clamped = min(1.0, max(0.0, float(progress)))
    return float(start) + (float(end) - float(start)) * clamped


def clamp_ent_coef(value: float, config: Config) -> float:
    return float(min(float(config.ent_coef_max), max(float(config.ent_coef_min), float(value))))


def adaptive_ent_coef_step(value: float, mean_entropy: float, config: Config) -> float:
    """One entropy-targeting update (SAC-style automatic temperature): nudge ent_coef so the
    mean policy entropy approaches ent_coef_target_entropy, then clamp to [min, max]. Entropy
    above target lowers the coefficient; entropy below target raises it."""
    updated = float(value) - float(config.ent_coef_adjust_rate) * (
        float(mean_entropy) - float(config.ent_coef_target_entropy)
    )
    return clamp_ent_coef(updated, config)


def ppo_loss(
    agent: Agent,
    batch: Dict[str, torch.Tensor],
    config: Config,
    *,
    ref_agent: Optional[Agent] = None,
    ent_coef: float,
    kl_coef: float,
    shape_adv_weight: float,
    norm_separately: bool,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    out = agent.forward(batch["obs"])
    logits = out["logits"]
    new_score_value = out["score_value"]
    new_shape_value = out["shape_value"]
    dist = agent.distribution(logits)
    actions = batch["action"].long().clamp(0, 2)
    new_logprob = dist.log_prob(actions).sum(dim=-1)
    entropy = dist.entropy().sum(dim=-1)

    old_logprob = batch["old_logprob"]
    logratio = new_logprob - old_logprob
    ratio = logratio.exp()

    score_adv = batch["score_adv"]
    shape_adv = batch["shape_adv"]
    if norm_separately:
        if score_adv.numel() > 1:
            score_adv = normalize_advantage(score_adv)
        if shape_adv.numel() > 1:
            shape_adv = normalize_advantage(shape_adv)
        advantages = score_adv + float(shape_adv_weight) * shape_adv
    else:
        advantages = score_adv + float(shape_adv_weight) * shape_adv
        if config.norm_adv and advantages.numel() > 1:
            advantages = normalize_advantage(advantages)

    pg_loss1 = -advantages * ratio
    pg_loss2 = -advantages * torch.clamp(ratio, 1.0 - config.clip_coef, 1.0 + config.clip_coef)
    pg_loss = torch.max(pg_loss1, pg_loss2).mean()

    if config.clip_vloss:
        score_v_unclipped = (new_score_value - batch["score_return"]).square()
        score_v_clipped = batch["old_score_value"] + torch.clamp(
            new_score_value - batch["old_score_value"],
            -config.clip_coef,
            config.clip_coef,
        )
        score_v_loss = 0.5 * torch.max(score_v_unclipped, (score_v_clipped - batch["score_return"]).square()).mean()
        shape_v_unclipped = (new_shape_value - batch["shape_return"]).square()
        shape_v_clipped = batch["old_shape_value"] + torch.clamp(
            new_shape_value - batch["old_shape_value"],
            -config.clip_coef,
            config.clip_coef,
        )
        shape_v_loss = 0.5 * torch.max(shape_v_unclipped, (shape_v_clipped - batch["shape_return"]).square()).mean()
    else:
        score_v_loss = 0.5 * (new_score_value - batch["score_return"]).square().mean()
        shape_v_loss = 0.5 * (new_shape_value - batch["shape_return"]).square().mean()
    entropy_loss = entropy.mean()
    loss = pg_loss + config.vf_coef * (score_v_loss + shape_v_loss) - float(ent_coef) * entropy_loss

    kl_to_bc_value = 0.0
    if ref_agent is not None and float(kl_coef) > 0.0:
        with torch.no_grad():
            ref_logits = ref_agent.forward(batch["obs"])["logits"]
        kl_to_bc = categorical_kl(logits, ref_logits).mean()
        loss = loss + float(kl_coef) * kl_to_bc
        kl_to_bc_value = float(kl_to_bc.detach().cpu())

    with torch.no_grad():
        old_approx_kl = (-logratio).mean()
        approx_kl = ((ratio - 1.0) - logratio).mean()
        clipfrac = ((ratio - 1.0).abs() > config.clip_coef).float().mean()
    return loss, {
        "loss": float(loss.detach().cpu()),
        "policy_loss": float(pg_loss.detach().cpu()),
        "score_value_loss": float(score_v_loss.detach().cpu()),
        "shape_value_loss": float(shape_v_loss.detach().cpu()),
        "entropy": float(entropy_loss.detach().cpu()),
        "kl_to_bc": kl_to_bc_value,
        "ent_coef": float(ent_coef),
        "kl_coef": float(kl_coef),
        "old_approx_kl": float(old_approx_kl.detach().cpu()),
        "approx_kl": float(approx_kl.detach().cpu()),
        "clipfrac": float(clipfrac.detach().cpu()),
        "adv_mean": float(advantages.detach().mean().cpu()),
        "adv_std": float(advantages.detach().std(unbiased=False).cpu()),
    }


def latest_or_fail(config: Config) -> Path:
    path = latest_checkpoint_path(config)
    if not path.exists():
        raise FileNotFoundError("No latest checkpoint found. Run train_bc.py first.")
    return path


def build_bc_reference(config: Config, agent: Agent, device: torch.device) -> Agent:
    """Frozen behavior-cloning anchor for the KL-to-BC penalty. Prefers bc_final.pt so the
    anchor stays the original BC policy across resumes; falls back to the loaded weights."""
    ref = Agent(
        input_shape=(config.stack_size, config.frame_height, config.frame_width),
        impala_channels=config.impala_channels,
        hidden_dim=config.hidden_dim,
    ).to(device)
    bc_path = bc_final_checkpoint_path(config)
    if bc_path.exists():
        load_checkpoint(bc_path, ref, optimizer=None, device=device, strict=False)
        print(f"[ppo] KL-to-BC anchor = {bc_path}")
    else:
        ref.load_state_dict(copy.deepcopy(agent.state_dict()))
        print("[ppo] KL-to-BC anchor = loaded initial weights (bc_final.pt missing)")
    ref.eval()
    for parameter in ref.parameters():
        parameter.requires_grad_(False)
    return ref


def warmup_value_heads(agent: Agent, dataset: PPORolloutDataset, config: Config, device: torch.device, minibatch_size: int) -> None:
    """Critic-only warmup: fit the two value heads to the materialized returns before any
    policy update, because the BC value heads are calibrated to a different scale than GAE."""
    params = list(agent.score_critic.parameters()) + list(agent.shape_critic.parameters())
    optimizer = torch.optim.Adam(params, lr=config.value_warmup_lr, eps=config.adam_eps)
    loader = DataLoader(dataset, batch_size=minibatch_size, shuffle=True, num_workers=0, drop_last=False)
    agent.train()
    steps = 0
    while steps < int(config.value_warmup_steps):
        for batch in loader:
            obs = batch["obs"].to(device)
            score_return = batch["score_return"].to(device)
            shape_return = batch["shape_return"].to(device)
            out = agent.forward(obs)
            loss = 0.5 * (
                (out["score_value"] - score_return).square().mean()
                + (out["shape_value"] - shape_return).square().mean()
            )
            agent.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            steps += 1
            if steps >= int(config.value_warmup_steps):
                break
    print(f"[ppo] value-head warmup done steps={steps}", flush=True)


def train(
    config: Config,
    stage: str,
    *,
    skip_collect: bool = False,
    fake_rollout: bool = False,
    diagnostic: bool = False,
) -> Path:
    set_seed(config.seed)
    device = resolve_device(config.device)
    is_initial = (stage == "initial") and not fake_rollout
    print(f"[ppo] device={device} stage={stage} iterations={config.total_updates} initial_stabilization={is_initial}")
    agent = Agent(
        input_shape=(config.stack_size, config.frame_height, config.frame_width),
        impala_channels=config.impala_channels,
        hidden_dim=config.hidden_dim,
    ).to(device)
    base_lr = config.ppo_initial_learning_rate if is_initial else config.learning_rate
    optimizer = torch.optim.Adam(agent.parameters(), lr=base_lr, eps=config.adam_eps)
    checkpoint_path = latest_checkpoint_path(config)
    if not checkpoint_path.exists() and not fake_rollout:
        checkpoint_path = latest_or_fail(config)
    if checkpoint_path.exists():
        step, loaded_stage = load_checkpoint(
            checkpoint_path,
            agent,
            optimizer=None,
            device=device,
            strict=False,
        )
        train_state = load_training_state(checkpoint_path) if loaded_stage.startswith("ppo") else {}
        print(
            f"[ppo] loaded latest checkpoint step={step} stage={loaded_stage} "
            f"global_update={int(train_state.get('global_update', 0))}"
        )
    else:
        # Fake rollouts may start from fresh weights; real PPO training still requires a checkpoint.
        step, loaded_stage, train_state = 0, "fresh", {}
        print("[ppo] no latest checkpoint; starting fake-rollout diagnostic from fresh weights")
    if not fake_rollout and loaded_stage.startswith("ppo") and not list_model_pool(config):
        raise RuntimeError(
            "Latest checkpoint is a PPO checkpoint, but the model pool has no eligible entries. "
            "This usually means only old smoke/fake outputs are present; run formal train_bc.py "
            "and train_ppo.py --stage initial before pool/continued PPO training."
        )
    if config.resume_ppo_optimizer and loaded_stage.startswith("ppo"):
        step, loaded_stage = load_checkpoint(
            checkpoint_path,
            agent,
            optimizer=optimizer,
            device=device,
            strict=False,
            load_optimizer=True,
        )
    global_update = int(train_state.get("global_update", 0))
    value_warmup_done = bool(train_state.get("value_warmup_done", False))
    ent_coef_auto_value = clamp_ent_coef(
        float(train_state.get("ent_coef_auto_value", config.ent_coef_auto_init)), config
    )
    if config.ent_coef_auto:
        print(
            f"[ppo] adaptive ent_coef ON: start={ent_coef_auto_value:.5f} "
            f"range=[{config.ent_coef_min:.5f},{config.ent_coef_max:.5f}] "
            f"target_entropy={config.ent_coef_target_entropy:.3f} rate={config.ent_coef_adjust_rate:.5f}",
            flush=True,
        )

    ref_agent = build_bc_reference(config, agent, device) if (is_initial and config.kl_to_bc_coef_start > 0) else None
    update_epochs = config.ppo_initial_update_epochs if is_initial else config.update_epochs
    target_kl = config.ppo_initial_target_kl if is_initial else config.target_kl

    metrics_path = resolve_path(config.metrics_dir) / f"ppo_{stage}_metrics.jsonl"
    update_step = 0
    start_time = time.time()
    final_path = checkpoint_path

    for update in range(config.total_updates):
        diagnostic_iteration = bool(diagnostic or fake_rollout)
        if fake_rollout:
            files = [create_fake_rollout(config)]
        elif skip_collect:
            files = discover_latest_rollout_files(config)
        else:
            summaries = run_collection(config, stage=stage)
            # A crashed env (last_error set) is a real failure -> abort, so we never silently train
            # on broken collection. But an env that ran cleanly yet scored 0 points in the whole
            # window (no point-bounded data; common when two near-peer strong policies stalemate,
            # especially with a hard recency curriculum) is a benign degenerate outcome: drop that
            # env and train on the rest, rather than aborting the whole iteration.
            errored = [item for item in summaries if item.get("last_error")]
            if errored:
                raise RuntimeError(
                    "Rollout collection crashed for some env(s): " + json.dumps(errored, ensure_ascii=False)
                )
            files = [Path(str(item["saved_path"])) for item in summaries if item.get("saved_path")]
            if not files:
                raise RuntimeError("Rollout collection produced no complete point-bounded training files.")
            no_data = [item for item in summaries if not item.get("saved_path")]
            if no_data:
                print(
                    f"[ppo] {len(no_data)}/{len(summaries)} env(s) ran but scored 0 points "
                    f"(no point-bounded data); training on the other {len(files)}.",
                    flush=True,
                )
            total_steps = sum(int(item.get("steps", 0)) for item in summaries)
            total_skipped = sum(int(item.get("stutter_skipped", 0)) for item in summaries)
            clean_envs = sum(1 for item in summaries if item.get("stutter_clean_env"))
            selfplay_envs = sum(1 for item in summaries if item.get("selfplay_env"))
            if total_steps > 0:
                print(
                    f"[ppo] stutter: skipped {total_skipped}/{total_steps} frames "
                    f"({100.0 * total_skipped / total_steps:.1f}%); "
                    f"{clean_envs}/{len(summaries)} envs ran clean; "
                    f"{selfplay_envs}/{len(summaries)} envs self-play (both sides trained)",
                    flush=True,
                )

        dataset = PPORolloutDataset(config, files=files)
        if config.recompute_gae_each_iteration:
            materialized = dataset.materialize_from_model(agent, device, batch_size=config.batch_size)
            print(
                "[ppo] materialized "
                f"iteration={update} samples={materialized['samples']:.0f} "
                f"adv_std={materialized['combined_adv_std']:.5f}",
                flush=True,
            )
        minibatch_size = min(
            int(config.batch_size),
            max(1, int(math.ceil(len(dataset) / max(1, int(config.num_minibatches))))),
        )

        if is_initial and not value_warmup_done and not diagnostic_iteration and int(config.value_warmup_steps) > 0:
            warmup_value_heads(agent, dataset, config, device, minibatch_size)
            if config.recompute_gae_each_iteration:
                dataset.materialize_from_model(agent, device, batch_size=config.batch_size)
            value_warmup_done = True

        if is_initial:
            progress = global_update / max(1, int(config.ppo_anneal_updates))
            ent_coef = linear_anneal(config.ent_coef_start, config.ent_coef_end, progress)
            kl_coef = linear_anneal(config.kl_to_bc_coef_start, config.kl_to_bc_coef_end, progress)
            lr = base_lr * min(1.0, (global_update + 1) / max(1, int(config.ppo_initial_lr_warmup_updates)))
        else:
            ent_coef = config.ent_coef
            kl_coef = 0.0
            lr = base_lr
        # Adaptive entropy coefficient: when enabled, this iteration uses the controller's
        # persisted value (overriding the schedule/constant above for ent_coef only); kl_coef
        # and lr are untouched. The value is updated after the epoch loop from observed entropy.
        if config.ent_coef_auto:
            ent_coef = clamp_ent_coef(ent_coef_auto_value, config)
        for group in optimizer.param_groups:
            group["lr"] = lr

        num_workers = max(0, int(config.num_workers))
        loader_kwargs = {
            "batch_size": minibatch_size,
            "shuffle": True,
            "num_workers": num_workers,
            "drop_last": False,
            "pin_memory": device.type == "cuda",
        }
        if num_workers > 0:
            loader_kwargs["prefetch_factor"] = 2
        loader = DataLoader(dataset, **loader_kwargs)
        print(
            f"[ppo] dataloader workers={num_workers} minibatch={minibatch_size} "
            f"lr={lr:.2e} ent_coef={ent_coef:.4f} kl_coef={kl_coef:.4f} update_epochs={update_epochs}",
            flush=True,
        )
        early_stop = False
        entropy_samples = []
        for epoch in range(update_epochs):
            for batch in loader:
                batch = {key: value.to(device) if torch.is_tensor(value) else value for key, value in batch.items()}
                loss, metrics = ppo_loss(
                    agent,
                    batch,
                    config,
                    ref_agent=ref_agent,
                    ent_coef=ent_coef,
                    kl_coef=kl_coef,
                    shape_adv_weight=config.ppo_shape_adv_weight,
                    norm_separately=config.norm_adv_separately,
                )
                entropy_samples.append(metrics["entropy"])
                # Strict trust region: approx_kl is measured pre-update on this minibatch, so
                # if the policy has already drifted past target we stop WITHOUT applying one
                # more over-threshold update. (The first minibatch after materialize has
                # approx_kl~=0, so every iteration still makes at least one update.)
                if config.ppo_kl_early_stop_per_minibatch and target_kl > 0 and metrics["approx_kl"] > target_kl:
                    early_stop = True
                    print(f"[ppo] early stop before update: kl {metrics['approx_kl']:.5f} > {target_kl:.5f}")
                    break
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(agent.parameters(), config.max_grad_norm)
                optimizer.step()
                update_step += 1
                if update_step % 10 == 0:
                    row = {
                        "update_step": update_step,
                        "iteration": update,
                        "global_update": global_update,
                        "epoch": epoch,
                        "samples": len(dataset),
                        "minibatch_size": minibatch_size,
                        "lr": lr,
                        "sps": float(update_step * int(batch["obs"].shape[0]) / max(time.time() - start_time, 1e-6)),
                        **metrics,
                    }
                    write_jsonl(metrics_path, row)
                    print(
                        f"[ppo] step={update_step:06d} loss={metrics['loss']:.5f} "
                        f"policy={metrics['policy_loss']:.5f} kl={metrics['approx_kl']:.5f} "
                        f"kl_bc={metrics['kl_to_bc']:.5f}",
                        flush=True,
                    )
            if early_stop:
                break

        if config.ent_coef_auto:
            mean_entropy = float(np.mean(entropy_samples)) if entropy_samples else config.ent_coef_target_entropy
            ent_coef_auto_value = adaptive_ent_coef_step(ent_coef_auto_value, mean_entropy, config)
            print(
                f"[ppo] adaptive ent_coef: mean_entropy={mean_entropy:.4f} "
                f"target={config.ent_coef_target_entropy:.4f} this_iter={ent_coef:.5f} "
                f"-> next={ent_coef_auto_value:.5f}",
                flush=True,
            )

        global_update += 1
        final_step = int(step) + int(update_step)
        checkpoint_dir = resolve_path(config.diagnostics_dir) / "checkpoints" if diagnostic_iteration else resolve_path(config.checkpoint_dir)
        tag = f"ppo_{stage}_diagnostic" if diagnostic_iteration else f"ppo_{stage}"
        final_path = checkpoint_dir / f"{tag}_step_{final_step:08d}.pt"
        save_checkpoint(
            final_path,
            agent,
            optimizer,
            config,
            final_step,
            stage=tag,
            update_latest=not diagnostic_iteration,
            extra={
                "global_update": global_update,
                "value_warmup_done": value_warmup_done,
                "ent_coef_auto_value": ent_coef_auto_value,
            },
        )
        print(f"[ppo] saved iteration={update} {final_path}")
        if diagnostic_iteration:
            print("[ppo] diagnostic/fake run; latest checkpoint and model pool were not updated")
        else:
            metadata = register_checkpoint(config, final_path, final_step, tag=f"ppo_{stage}")
            print(f"[ppo] registered {metadata['model_id']}")
            removed = prune_step_checkpoints(config, config.ppo_checkpoint_keep)
            if removed:
                print(f"[ppo] pruned {removed} old step checkpoint(s); model pool keeps opponents")

    return final_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    add_path_arguments(parser, unity=True)
    parser.add_argument("--stage", choices=["initial", "pool"], default="initial")
    parser.add_argument("--skip-collect", action="store_true")
    parser.add_argument("--fake-rollout", action="store_true")
    parser.add_argument("--updates", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--num-envs", type=int, default=None)
    parser.add_argument("--collect-seconds", type=float, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--policy-device", type=str, default=None)
    parser.add_argument("--diagnostic", action="store_true")
    parser.add_argument("--stutter", action="store_true", help="Enable frame-skip (stutter) augmentation during collection.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = make_config(
        total_updates=args.updates,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        num_envs=args.num_envs,
        collect_seconds=args.collect_seconds,
        device=args.device,
        rollout_policy_device=args.policy_device,
        rollout_stutter_enabled=True if args.stutter else None,
        **path_overrides_from_args(args),
    )
    train(config, args.stage, skip_collect=args.skip_collect, fake_rollout=args.fake_rollout, diagnostic=args.diagnostic)


if __name__ == "__main__":
    main()
