"""Behavior cloning pretraining entrypoint."""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, Optional

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from torch.utils.data import DataLoader

from Final_Project.bc_dataset import BehaviorCloningDataset, discover_human_files, scan_human_data
from Final_Project.config import Config, add_path_arguments, make_config, path_overrides_from_args, resolve_path
from Final_Project.model import Agent, action_ce_loss_per_sample, resolve_device
from Final_Project.policy_pool import bc_final_checkpoint_path, register_checkpoint, save_checkpoint


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def masked_mean(value: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask = mask.float()
    return (value * mask).sum() / mask.sum().clamp_min(1.0)


def write_jsonl(path: Path, row: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def make_loader(dataset, config: Config, device: torch.device, *, shuffle: bool) -> DataLoader:
    num_workers = max(0, int(config.num_workers))
    loader_kwargs = {
        "batch_size": config.batch_size,
        "shuffle": shuffle,
        "num_workers": num_workers,
        "drop_last": False,
        "pin_memory": device.type == "cuda",
    }
    if num_workers > 0:
        loader_kwargs["prefetch_factor"] = 2
    return DataLoader(dataset, **loader_kwargs)


@torch.no_grad()
def eval_action_accuracy(model: Agent, loader: DataLoader, device: torch.device) -> float:
    """Mean per-head argmax accuracy over winner (action_mask=1) validation samples."""
    model.eval()
    correct = 0.0
    count = 0.0
    for batch in loader:
        obs = batch["obs"].to(device)
        actions = batch["action"].to(device)
        action_mask = batch["action_mask"].to(device)
        logits = model(obs)["logits"]
        pred = logits.argmax(dim=-1)
        per_sample = (pred == actions).float().mean(dim=-1)
        correct += float((per_sample * action_mask).sum())
        count += float(action_mask.sum())
    return correct / max(count, 1.0)


def train(config: Config, *, max_files: int | None = None, diagnostic: bool = False) -> Path:
    set_seed(config.seed)
    device = resolve_device(config.device)
    print(f"[bc] device={device} stack={config.stack_size} batch={config.batch_size}")
    print(f"[bc] winners_only_actor={config.bc_winners_only_actor} val_fraction={config.bc_val_fraction}")
    print(f"[bc] data={json.dumps(scan_human_data(config), ensure_ascii=False)}")

    all_files = discover_human_files(config)
    if max_files is not None and int(max_files) > 0:
        all_files = all_files[: int(max_files)]
        print(f"[bc] smoke subset files={len(all_files)}")

    val_loader: Optional[DataLoader] = None
    if diagnostic or len(all_files) < 2:
        if not diagnostic and len(all_files) < 2:
            print("[bc] fewer than 2 files; skipping held-out validation")
        train_set: object = BehaviorCloningDataset(config, files=all_files or None)
    else:
        # Split by FILE, not by expanded per-frame sample: adjacent frames (overlapping
        # 32-stacks) and the two sides of one frame would otherwise straddle train/val and
        # leak. Holding out whole recordings is a genuinely leakage-free generalization test.
        generator = torch.Generator().manual_seed(int(config.seed))
        order = torch.randperm(len(all_files), generator=generator).tolist()
        n_val = max(1, int(round(len(all_files) * float(config.bc_val_fraction))))
        val_files = [all_files[i] for i in order[:n_val]]
        train_files = [all_files[i] for i in order[n_val:]]
        train_set = BehaviorCloningDataset(config, files=train_files)
        val_loader = make_loader(BehaviorCloningDataset(config, files=val_files), config, device, shuffle=False)
        print(f"[bc] split by file: train_files={len(train_files)} val_files={len(val_files)}")

    loader = make_loader(train_set, config, device, shuffle=True)
    model = Agent(
        input_shape=(config.stack_size, config.frame_height, config.frame_width),
        impala_channels=config.impala_channels,
        hidden_dim=config.hidden_dim,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate, eps=config.adam_eps)
    metrics_path = resolve_path(config.metrics_dir) / "bc_metrics.jsonl"
    step = 0
    started = time.time()
    best_acc = -1.0
    best_state: Optional[Dict[str, torch.Tensor]] = None
    checkpoint_dir = resolve_path(config.diagnostics_dir) / "checkpoints" if diagnostic else resolve_path(config.checkpoint_dir)

    def run_eval_and_checkpoint() -> None:
        nonlocal best_acc, best_state
        if diagnostic or val_loader is None:
            return
        accuracy = eval_action_accuracy(model, val_loader, device)
        # Weights-only trail checkpoint (no optimizer): BC never resumes mid-training and PPO
        # loads weights only, so keeping the Adam state here would just double the disk per eval.
        save_checkpoint(
            checkpoint_dir / f"bc_step_{step:08d}_acc_{int(round(accuracy * 10000)):05d}.pt",
            model,
            None,
            config,
            step,
            stage="bc",
            update_latest=False,
        )
        improved = accuracy > best_acc
        if improved:
            best_acc = accuracy
            best_state = copy.deepcopy(model.state_dict())
            save_checkpoint(bc_final_checkpoint_path(config), model, optimizer, config, step, stage="bc", update_latest=True)
        write_jsonl(metrics_path, {"step": step, "val_action_accuracy": accuracy, "best_val_action_accuracy": best_acc})
        print(f"[bc] eval step={step:06d} val_acc={accuracy:.4f} best={best_acc:.4f}{' *' if improved else ''}", flush=True)

    for epoch in range(config.bc_epochs):
        for batch in loader:
            model.train()
            obs = batch["obs"].to(device)
            actions = batch["action"].to(device)
            action_mask = batch["action_mask"].to(device)
            out = model(obs)
            action_loss = masked_mean(action_ce_loss_per_sample(out["logits"], actions), action_mask)
            if config.bc_train_value_heads:
                score_target = batch["score_target"].to(device)
                score_mask = batch["score_mask"].to(device)
                shape_target = batch["shape_target"].to(device)
                shape_mask = batch["shape_mask"].to(device)
                score_loss = masked_mean((out["score_value"] - score_target).square(), score_mask)
                shape_loss = masked_mean((out["shape_value"] - shape_target).square(), shape_mask)
                loss = action_loss + config.bc_value_coef * (score_loss + shape_loss)
            else:
                score_loss = torch.zeros((), device=device)
                shape_loss = torch.zeros((), device=device)
                loss = action_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
            optimizer.step()
            step += 1

            if step % config.bc_log_every == 0:
                row = {
                    "step": step,
                    "epoch": epoch,
                    "loss": float(loss.detach().cpu()),
                    "action_loss": float(action_loss.detach().cpu()),
                    "score_loss": float(score_loss.detach().cpu()),
                    "shape_loss": float(shape_loss.detach().cpu()),
                    "samples_per_second": float(step * config.batch_size / max(time.time() - started, 1e-6)),
                }
                write_jsonl(metrics_path, row)
                print(
                    f"[bc] step={step:06d} epoch={epoch} loss={row['loss']:.5f} "
                    f"action={row['action_loss']:.5f}",
                    flush=True,
                )
            if not diagnostic and config.bc_eval_every > 0 and step % config.bc_eval_every == 0:
                run_eval_and_checkpoint()
            if config.bc_max_steps > 0 and step >= config.bc_max_steps:
                break
        if config.bc_max_steps > 0 and step >= config.bc_max_steps:
            break

    # Final selection: latest.pt / bc_final.pt is the best validation-accuracy model.
    if not diagnostic and val_loader is not None:
        run_eval_and_checkpoint()
        if best_state is not None:
            model.load_state_dict(best_state)
            print(f"[bc] selected best checkpoint by val accuracy={best_acc:.4f}")

    if diagnostic:
        final_path = resolve_path(config.diagnostics_dir) / "checkpoints" / f"bc_diagnostic_step_{step:08d}.pt"
    else:
        final_path = bc_final_checkpoint_path(config)
    final_path = save_checkpoint(
        final_path,
        model,
        optimizer,
        config,
        step,
        stage="bc_diagnostic" if diagnostic else "bc",
        update_latest=not diagnostic,
    )
    print(f"[bc] saved {final_path}")
    if diagnostic:
        print("[bc] diagnostic run; latest checkpoint and model pool were not updated")
    else:
        metadata = register_checkpoint(config, final_path, step, tag="bc_final")
        print(f"[bc] registered {metadata['model_id']}")
    return final_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    add_path_arguments(parser, data=True)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--eval-every", type=int, default=None)
    parser.add_argument("--val-fraction", type=float, default=None)
    parser.add_argument("--train-value-heads", action="store_true")
    parser.add_argument("--no-train-value-heads", action="store_true")
    parser.add_argument("--winners-only-actor", action="store_true")
    parser.add_argument("--no-winners-only-actor", action="store_true")
    parser.add_argument("--max-files", type=int, default=None)
    parser.add_argument("--diagnostic", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = make_config(
        bc_epochs=args.epochs,
        bc_max_steps=args.max_steps,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        device=args.device,
        bc_eval_every=args.eval_every,
        bc_val_fraction=args.val_fraction,
        **path_overrides_from_args(args),
    )
    if args.train_value_heads:
        config.bc_train_value_heads = True
    if args.no_train_value_heads:
        config.bc_train_value_heads = False
    if args.winners_only_actor:
        config.bc_winners_only_actor = True
    if args.no_winners_only_actor:
        config.bc_winners_only_actor = False
    train(config, max_files=args.max_files, diagnostic=args.diagnostic)


if __name__ == "__main__":
    main()
