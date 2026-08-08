from __future__ import annotations

import json
import multiprocessing as mp
import os
import tempfile
import time
import unittest
from unittest import mock
from pathlib import Path

import numpy as np

# Keep test outputs in a temporary directory unless the caller configured one.
_ORIGINAL_TEST_OUTPUT_DIR = os.environ.get("DPICKLEBALL_OUTPUT_DIR")
_TEST_OUTPUT_TEMP: tempfile.TemporaryDirectory[str] | None = None
if not _ORIGINAL_TEST_OUTPUT_DIR:
    _TEST_OUTPUT_TEMP = tempfile.TemporaryDirectory(prefix="ballballyou-tests-")
    os.environ["DPICKLEBALL_OUTPUT_DIR"] = _TEST_OUTPUT_TEMP.name

from Final_Project.config import make_config
from Final_Project.preprocess import (
    action_from_canonical,
    action_to_canonical,
    canonicalize_frame,
    canonicalize_mask_code,
    color_masks,
    mirror_action,
    signed_mask_code,
    stack_window,
)
from Final_Project.rewards import compute_gae, derive_shape_rewards, normalize_score_pair, perspective_score_reward


def tearDownModule() -> None:
    if _TEST_OUTPUT_TEMP is None:
        return
    if _ORIGINAL_TEST_OUTPUT_DIR is None:
        os.environ.pop("DPICKLEBALL_OUTPUT_DIR", None)
    else:
        os.environ["DPICKLEBALL_OUTPUT_DIR"] = _ORIGINAL_TEST_OUTPUT_DIR
    _TEST_OUTPUT_TEMP.cleanup()


def close_test_memmaps(*objects: object) -> None:
    """Close memory maps before Windows removes the temporary directory."""
    seen: set[int] = set()

    def close_one(value: object) -> None:
        if value is None or id(value) in seen:
            return
        seen.add(id(value))
        if isinstance(value, np.memmap):
            mmap = getattr(value, "_mmap", None)
            if mmap is not None:
                mmap.close()
            return
        if isinstance(value, (list, tuple)):
            for item in value:
                close_one(item)
            return
        for attribute in ("data", "mask_codes", "files"):
            if hasattr(value, attribute):
                close_one(getattr(value, attribute))

    for item in objects:
        close_one(item)


def sleep_forever() -> None:
    while True:
        time.sleep(1.0)


class PreprocessTests(unittest.TestCase):
    def test_color_masks_are_separable_and_racket_union_is_exact(self) -> None:
        frame = np.zeros((51, 131, 3), dtype=np.uint8)
        frame[:] = np.array([144, 220, 254], dtype=np.uint8)
        frame[10:14, 10:14] = np.array([240, 240, 48], dtype=np.uint8)  # ball
        frame[20:22, 80:84] = np.array([144, 240, 192], dtype=np.uint8)  # trail
        frame[30:36, 30:40] = np.array([240, 176, 80], dtype=np.uint8)  # face
        frame[34:39, 40:43] = np.array([16, 112, 94], dtype=np.uint8)  # handle

        masks = color_masks(frame)
        names = ["ball", "trail", "paddle_face", "handle"]
        for i, left in enumerate(names):
            for right in names[i + 1 :]:
                self.assertEqual(int((masks[left] & masks[right]).sum()), 0, (left, right))
        self.assertTrue(np.array_equal(masks["paddle_face"] | masks["handle"], masks["racket_union"]))
        code = signed_mask_code(frame)
        self.assertEqual(int((code == -2).sum()), int(masks["ball"].sum()))
        self.assertEqual(int((code == -1).sum()), int(masks["trail"].sum()))
        self.assertEqual(int((code == 2).sum()), int(masks["paddle_face"].sum()))
        self.assertEqual(int((code == 1).sum()), int(masks["handle"].sum()))

    def test_right_mask_mirror_matches_mirrored_rgb_extraction(self) -> None:
        frame = np.zeros((51, 131, 3), dtype=np.uint8)
        frame[:] = np.array([144, 220, 254], dtype=np.uint8)
        frame[8:12, 7:11] = np.array([240, 240, 48], dtype=np.uint8)
        frame[16:18, 95:99] = np.array([144, 240, 192], dtype=np.uint8)
        frame[30:35, 20:28] = np.array([240, 176, 80], dtype=np.uint8)
        frame[33:38, 28:31] = np.array([16, 112, 94], dtype=np.uint8)

        mirrored_rgb_code = signed_mask_code(canonicalize_frame(frame, side_id=1))
        mirrored_code = canonicalize_mask_code(signed_mask_code(frame), side_id=1)

        self.assertTrue(np.array_equal(mirrored_rgb_code, mirrored_code))

    def test_action_mirror_round_trip(self) -> None:
        actions = np.array(
            [
                [0, 0, 0],
                [1, 1, 1],
                [2, 2, 2],
                [0, 1, 2],
                [2, 1, 0],
            ],
            dtype=np.int64,
        )
        self.assertTrue(np.array_equal(mirror_action(mirror_action(actions)), actions))
        canonical = action_to_canonical(actions, side_id=1)
        restored = action_from_canonical(canonical, side_id=1)
        self.assertTrue(np.array_equal(restored, actions))

    def test_stack_window_padding_and_right_flip(self) -> None:
        masks = np.zeros((3, 51, 131), dtype=np.int8)
        masks[0, :, 0] = 2
        masks[1, :, 1] = 1
        masks[2, :, 2] = -2
        left = stack_window(masks, t=1, stack_size=4, side_id=0)
        right = stack_window(masks, t=1, stack_size=4, side_id=1)
        self.assertEqual(left.shape, (4, 51, 131))
        self.assertEqual(float(left[0, 0, 0]), 1.0)
        self.assertEqual(float(right[0, 0, -1]), 1.0)

    def test_stack_window_respects_episode_start(self) -> None:
        masks = np.zeros((5, 51, 131), dtype=np.int8)
        masks[0, :, 0] = 2
        masks[3, :, 3] = 1
        episode_start = np.array([True, False, False, True, False])
        stacked = stack_window(masks, t=4, stack_size=4, side_id=0, episode_start=episode_start)
        self.assertEqual(stacked.shape, (4, 51, 131))
        self.assertEqual(float(stacked[0, 0, 0]), 0.0)
        self.assertEqual(float(stacked[0, 0, 3]), 0.5)
        self.assertEqual(float(stacked[2, 0, 3]), 0.5)
        self.assertEqual(float(stacked[-1, 0, 3]), 0.0)

    def test_mask_cache_is_published_without_temp_leftovers(self) -> None:
        from Final_Project.preprocess import cache_path_for_npy, load_or_create_mask_codes

        with tempfile.TemporaryDirectory() as temp_dir:
            temp = Path(temp_dir)
            dtype = np.dtype([("frame", np.uint8, (51, 131, 3))])
            data = np.empty(2, dtype=dtype)
            data["frame"] = np.array([144, 220, 254], dtype=np.uint8)
            path = temp / "frames.npy"
            np.save(path, data)
            config = make_config(cache_dir=str(temp / "cache"))

            masks = load_or_create_mask_codes(path, config)
            cache_path = cache_path_for_npy(path, config)
            try:
                self.assertEqual(masks.shape, (2, 51, 131))
                self.assertTrue(cache_path.exists())
                self.assertEqual(list(cache_path.parent.glob("*.tmp.npy")), [])
            finally:
                close_test_memmaps(masks)


class ModelTests(unittest.TestCase):
    def test_default_training_dataloader_workers_is_eight(self) -> None:
        config = make_config()

        self.assertEqual(config.num_workers, 8)

    def test_model_forward_shapes(self) -> None:
        try:
            import torch
        except Exception:
            self.skipTest("torch is not installed in this interpreter")
        from Final_Project.model import Agent

        config = make_config()
        model = Agent(
            input_shape=(config.stack_size, config.frame_height, config.frame_width),
            impala_channels=config.impala_channels,
            hidden_dim=config.hidden_dim,
        )
        obs = torch.randn(2, config.stack_size, config.frame_height, config.frame_width)
        action, logprob, entropy, score_value, shape_value = model.get_action_and_value(obs)
        self.assertEqual(tuple(action.shape), (2, 3))
        self.assertEqual(tuple(logprob.shape), (2,))
        self.assertEqual(tuple(entropy.shape), (2,))
        self.assertEqual(tuple(score_value.shape), (2,))
        self.assertEqual(tuple(shape_value.shape), (2,))

    def test_saved_checkpoint_weights_are_fp32_and_carry_extra_state(self) -> None:
        try:
            import torch
        except Exception:
            self.skipTest("torch is not installed in this interpreter")
        from Final_Project.model import Agent
        from Final_Project.policy_pool import load_training_state, save_checkpoint

        with tempfile.TemporaryDirectory() as temp_dir:
            temp = Path(temp_dir)
            config = make_config(
                checkpoint_dir=str(temp / "checkpoints"),
                model_pool_dir=str(temp / "pool"),
                diagnostics_dir=str(temp / "diagnostics"),
                cache_dir=str(temp / "cache"),
            )
            model = Agent(
                input_shape=(config.stack_size, config.frame_height, config.frame_width),
                impala_channels=config.impala_channels,
                hidden_dim=config.hidden_dim,
            )
            optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
            path = save_checkpoint(
                temp / "ckpt.pt", model, optimizer, config, step=1, stage="ppo_initial",
                extra={"global_update": 7, "value_warmup_done": True},
            )
            checkpoint = torch.load(path, map_location="cpu")

            self.assertTrue(
                all(tensor.dtype == torch.float32 for tensor in checkpoint["model_state"].values() if tensor.is_floating_point())
            )
            state = load_training_state(path)
            self.assertEqual(int(state["global_update"]), 7)
            self.assertTrue(bool(state["value_warmup_done"]))


class RewardsTests(unittest.TestCase):
    def test_score_reward_accepts_one_hot_and_zero_sum_pairs(self) -> None:
        one_hot = np.array([[1, 0], [0, 1], [0, 0]], dtype=np.float32)
        zero_sum = np.array([[1, -1], [-1, 1], [0, 0]], dtype=np.float32)
        winner_only_negative = np.array([[0, -1], [-1, 0], [-1, -1]], dtype=np.float32)

        np.testing.assert_allclose(normalize_score_pair(one_hot), one_hot)
        np.testing.assert_allclose(normalize_score_pair(zero_sum), one_hot)
        np.testing.assert_allclose(normalize_score_pair(winner_only_negative), np.array([[1, 0], [0, 1], [0, 0]]))
        np.testing.assert_allclose(perspective_score_reward(one_hot, side_id=0), np.array([1, -1, 0]))
        np.testing.assert_allclose(perspective_score_reward(zero_sum, side_id=0), np.array([1, -1, 0]))
        np.testing.assert_allclose(perspective_score_reward(zero_sum, side_id=1), np.array([-1, 1, 0]))

    def test_shape_reward_resets_at_done_boundaries(self) -> None:
        masks = np.zeros((55, 51, 131), dtype=np.int8)
        masks[:20, 10, 10] = -2
        masks[20:50, 10, 120] = -2
        reset_events = np.zeros(55, dtype=bool)
        reset_events[10] = True

        rewards = derive_shape_rewards(
            masks,
            value=0.5,
            min_source_frames=20,
            min_target_frames=30,
            reset_events=reset_events,
        )

        self.assertEqual(float(np.abs(rewards).sum()), 0.0)

    def test_shape_reward_ball_only_allows_short_gap_and_emits_once(self) -> None:
        masks = np.zeros((60, 51, 131), dtype=np.int8)
        masks[:15, 10, 10] = -2
        masks[20:45, 10, 120] = -2

        rewards = derive_shape_rewards(
            masks,
            value=0.5,
            ratio_threshold=0.90,
            min_source_frames=15,
            min_target_frames=25,
            max_gap_frames=5,
            side_mode="ball_only",
        )
        event_frames = np.flatnonzero(np.abs(rewards).sum(axis=-1) > 0)

        np.testing.assert_array_equal(event_frames, np.array([20]))
        np.testing.assert_allclose(rewards[20], np.array([0.5, -0.5], dtype=np.float32))

    def test_shape_reward_ball_only_rejects_too_long_gap(self) -> None:
        masks = np.zeros((60, 51, 131), dtype=np.int8)
        masks[:15, 10, 10] = -2
        masks[21:46, 10, 120] = -2

        rewards = derive_shape_rewards(
            masks,
            value=0.5,
            ratio_threshold=0.90,
            min_source_frames=15,
            min_target_frames=25,
            max_gap_frames=5,
            side_mode="ball_only",
        )

        self.assertEqual(float(np.abs(rewards).sum()), 0.0)

    def test_dense_pbrs_does_not_bootstrap_from_boundary_potential(self) -> None:
        from Final_Project.rewards import _dense_side_rewards

        config = make_config()  # shape_potential_scale=0.3, shape_gamma=0.985
        masks = np.zeros((4, 51, 131), dtype=np.int8)
        masks[:, 10, 0] = -2  # ball pinned at column 0 -> phi_pot = -0.3 every frame
        boundary = np.array([False, False, False, True])

        out = _dense_side_rewards(masks, boundary, config)

        drift = (0.985 - 1.0) * (-0.3)  # within-episode PBRS step = 0.0045
        # t=2 bootstraps into the terminal frame t=3, so its next potential is 0, not -0.3:
        # F = gamma*0 - (-0.3) = +0.3 (the accumulated potential is repaid at episode end).
        np.testing.assert_allclose(out, np.array([drift, drift, 0.3, 0.0], dtype=np.float32), atol=1e-6)

    def test_miss_penalty_ramps_with_depth_and_caps(self) -> None:
        from Final_Project.rewards import _dense_side_rewards

        config = make_config(
            shape_distance_reward_max=0.0,
            shape_potential_scale=0.0,
            shape_hit_reward=0.0,
            shape_miss_penalty_per_pixel=0.1,
            shape_miss_penalty_cap=0.5,
        )
        masks = np.zeros((5, 51, 131), dtype=np.int8)
        masks[:, 20:31, 30:35] = 2  # paddle: rows 20-30, cols 30-34 -> back edge p_min=30
        for t, ball_col in enumerate([32, 31, 30, 28, 25]):  # m = 30 - ball_col + 3 = 1,2,3,5,8
            masks[t, 40, ball_col] = -2  # ball below the paddle rows, so no contact, only the column test
        boundary = np.zeros(5, dtype=bool)

        out = _dense_side_rewards(masks, boundary, config)

        np.testing.assert_allclose(out, np.array([-0.1, -0.2, -0.3, -0.5, -0.5], dtype=np.float32), atol=1e-6)

    def test_hit_reward_requires_ball_returned_toward_opponent(self) -> None:
        from Final_Project.rewards import _dense_side_rewards

        config = make_config(
            shape_distance_reward_max=0.0,
            shape_potential_scale=0.0,
            shape_miss_penalty_per_pixel=0.0,
            shape_hit_reward=0.2,
            shape_hit_lookahead_frames=5,
        )
        boundary = np.zeros(3, dtype=bool)

        returned = np.zeros((3, 51, 131), dtype=np.int8)
        returned[:, 20:31, 30] = 2  # paddle at col 30
        returned[0, 25, 31] = -2  # contact at col 31
        returned[1, 25, 33] = -2  # ball moves +x (toward opponent)
        returned[2, 25, 35] = -2
        out_returned = _dense_side_rewards(returned, boundary, config)
        self.assertAlmostEqual(float(out_returned[0]), 0.2, places=5)

        pushed_out = np.zeros((3, 51, 131), dtype=np.int8)
        pushed_out[:, 20:31, 30] = 2
        pushed_out[0, 25, 31] = -2  # same contact
        pushed_out[1, 25, 29] = -2  # ball keeps going -x (out, unsaveable)
        pushed_out[2, 25, 27] = -2
        out_pushed = _dense_side_rewards(pushed_out, boundary, config)
        self.assertAlmostEqual(float(out_pushed[0]), 0.0, places=5)

    def test_compute_gae_propagates_terminal_transition_reward_backward(self) -> None:
        rewards = np.array([0.0, 0.0, 1.0, 0.0, 0.0, -1.0], dtype=np.float32)
        values = np.zeros_like(rewards)
        dones = np.array([False, False, True, False, False, True])

        advantages, returns = compute_gae(rewards, values, dones, gamma=0.99, gae_lambda=1.0)

        expected = np.array([0.99**2, 0.99, 1.0, -(0.99**2), -0.99, -1.0], dtype=np.float32)
        np.testing.assert_allclose(advantages, expected, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(returns, expected, rtol=1e-6, atol=1e-6)

    def test_compute_gae_matches_cleanrl_transition_done_formula(self) -> None:
        rewards = np.array([0.0, 0.0, 1.0, 0.0, 0.0, -1.0], dtype=np.float32)
        values = np.array([0.2, 0.4, 0.9, -0.1, 0.3, -0.8], dtype=np.float32)
        dones = np.array([False, False, True, False, False, True])
        gamma = 0.985
        gae_lambda = 0.95
        expected_adv = np.zeros_like(rewards)
        last_gae = 0.0
        for t in reversed(range(len(rewards))):
            next_nonterminal = 1.0 - float(dones[t])
            next_value = 0.0 if t == len(rewards) - 1 else float(values[t + 1])
            delta = rewards[t] + gamma * next_value * next_nonterminal - values[t]
            last_gae = delta + gamma * gae_lambda * next_nonterminal * last_gae
            expected_adv[t] = last_gae

        advantages, returns = compute_gae(rewards, values, dones, gamma=gamma, gae_lambda=gae_lambda)

        np.testing.assert_allclose(advantages, expected_adv, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(returns, expected_adv + values, rtol=1e-6, atol=1e-6)


class PPOBufferTests(unittest.TestCase):
    def test_rollout_file_infers_episode_start_from_done(self) -> None:
        from Final_Project.ppo_buffer import ROLLOUT_DTYPE, RolloutFile

        with tempfile.TemporaryDirectory() as temp_dir:
            temp = Path(temp_dir)
            legacy_dtype = np.dtype([item for item in ROLLOUT_DTYPE.descr if item[0] != "episode_start"])
            data = np.empty(3, dtype=legacy_dtype)
            data["frame"] = np.array([144, 220, 254], dtype=np.uint8)
            data["action_left"] = 0
            data["action_right"] = 0
            data["reward"] = 0
            data["done"] = False
            data["done"][1] = True
            data["train_left"] = True
            data["train_right"] = True
            data["old_logprob"] = 0.0
            data["old_score_value"] = 0.0
            data["old_shape_value"] = 0.0
            path = temp / "legacy_rollout.npy"
            np.save(path, data)
            config = make_config(cache_dir=str(temp / "cache"), rollout_dir=str(temp / "rollouts"))

            rollout = RolloutFile(path, config)
            try:
                self.assertTrue(np.array_equal(rollout.episode_start, np.array([True, False, True])))
            finally:
                close_test_memmaps(rollout)

    def test_latest_rollout_files_uses_only_latest_collect_dir(self) -> None:
        from Final_Project.ppo_buffer import discover_latest_rollout_files

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir) / "rollouts"
            old_dir = root / "collect_initial_20260101_000000"
            new_dir = root / "collect_initial_20260101_000100"
            old_dir.mkdir(parents=True)
            new_dir.mkdir(parents=True)
            np.save(old_dir / "old.npy", np.zeros(1, dtype=np.int8))
            np.save(new_dir / "new.npy", np.zeros(1, dtype=np.int8))
            os.utime(old_dir, (1, 1))
            os.utime(new_dir, (2, 2))
            config = make_config(rollout_dir=str(root), cache_dir=str(Path(temp_dir) / "cache"))

            files = discover_latest_rollout_files(config)

            self.assertEqual([path.name for path in files], ["new.npy"])

    def test_dataset_and_materialize_skip_non_training_side(self) -> None:
        import torch
        from Final_Project.ppo_buffer import PPORolloutDataset, ROLLOUT_DTYPE

        class CountingAgent(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.calls = 0

            def get_action_and_value(self, obs, action=None, deterministic=False):
                del deterministic
                self.calls += 1
                batch = obs.shape[0]
                zeros = torch.zeros(batch, dtype=torch.float32, device=obs.device)
                return action, zeros, zeros, zeros, zeros

        with tempfile.TemporaryDirectory() as temp_dir:
            temp = Path(temp_dir)
            data = np.empty(3, dtype=ROLLOUT_DTYPE)
            data["frame"] = np.array([144, 220, 254], dtype=np.uint8)
            data["action_left"] = 0
            data["action_right"] = 0
            data["reward"] = 0
            data["done"] = False
            data["episode_start"] = False
            data["episode_start"][0] = True
            data["train_left"] = True
            data["train_right"] = False
            data["old_logprob"] = 0.0
            data["old_score_value"] = 0.0
            data["old_shape_value"] = 0.0
            path = temp / "rollout.npy"
            np.save(path, data)
            config = make_config(cache_dir=str(temp / "cache"), rollout_dir=str(temp / "rollouts"))
            dataset = PPORolloutDataset(config, files=[path])
            agent = CountingAgent()
            try:
                dataset.materialize_from_model(agent, torch.device("cpu"), batch_size=2)

                self.assertEqual(len(dataset), 3)
                self.assertEqual(agent.calls, 2)
            finally:
                close_test_memmaps(dataset)


class PolicyPoolTests(unittest.TestCase):
    def test_diagnostic_checkpoints_do_not_update_latest_or_model_pool(self) -> None:
        import torch
        from Final_Project.model import Agent
        from Final_Project.policy_pool import (
            historical_model_spec,
            latest_checkpoint_path,
            list_model_pool,
            register_checkpoint,
            save_checkpoint,
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            temp = Path(temp_dir)
            config = make_config(
                checkpoint_dir=str(temp / "checkpoints"),
                model_pool_dir=str(temp / "pool"),
                diagnostics_dir=str(temp / "diagnostics"),
            )
            model = Agent(
                input_shape=(config.stack_size, config.frame_height, config.frame_width),
                impala_channels=config.impala_channels,
                hidden_dim=config.hidden_dim,
            )
            optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
            diagnostic_path = temp / "diagnostic.pt"
            normal_path = temp / "normal.pt"

            save_checkpoint(
                diagnostic_path,
                model,
                optimizer,
                config,
                step=1,
                stage="diagnostic",
                update_latest=False,
            )
            self.assertFalse(latest_checkpoint_path(config).exists())

            save_checkpoint(normal_path, model, optimizer, config, step=2, stage="bc", update_latest=True)
            old_style_path = temp / "old_style.pt"
            save_checkpoint(old_style_path, model, optimizer, config, step=3, stage="ppo", update_latest=False)
            with (temp / "pool" / "index.jsonl").open("a", encoding="utf-8") as file:
                file.write(
                    json.dumps(
                        {
                            "checkpoint_path": str(old_style_path),
                            "created_at": "2026-01-01T00:00:00",
                            "model_id": "old_style",
                            "step": 3,
                            "tag": "ppo_initial",
                        }
                    )
                    + "\n"
                )
            register_checkpoint(config, diagnostic_path, step=1, tag="diagnostic", diagnostic=True)
            normal = register_checkpoint(config, normal_path, step=2, tag="bc_final")

            self.assertTrue(latest_checkpoint_path(config).exists())
            self.assertEqual([row["model_id"] for row in list_model_pool(config)], [normal["model_id"]])

            with self.assertRaises(FileNotFoundError):
                historical_model_spec(config, allow_latest=False, rng=np.random.default_rng(0))

            ppo_path = temp / "ppo.pt"
            save_checkpoint(ppo_path, model, optimizer, config, step=4, stage="ppo_initial", update_latest=True)
            ppo = register_checkpoint(config, ppo_path, step=4, tag="ppo_initial")

            historical = historical_model_spec(config, allow_latest=False, rng=np.random.default_rng(0))

            self.assertEqual(historical["model_id"], normal["model_id"])
            self.assertNotEqual(historical["model_id"], ppo["model_id"])


    def test_prune_step_checkpoints_keeps_latest_bc_and_recent(self) -> None:
        import torch
        from Final_Project.config import resolve_path
        from Final_Project.model import Agent
        from Final_Project.policy_pool import (
            bc_final_checkpoint_path,
            latest_checkpoint_path,
            prune_step_checkpoints,
            save_checkpoint,
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            temp = Path(temp_dir)
            config = make_config(
                checkpoint_dir=str(temp / "checkpoints"),
                model_pool_dir=str(temp / "pool"),
                diagnostics_dir=str(temp / "diagnostics"),
            )
            model = Agent(
                input_shape=(config.stack_size, config.frame_height, config.frame_width),
                impala_channels=config.impala_channels,
                hidden_dim=config.hidden_dim,
            )
            save_checkpoint(bc_final_checkpoint_path(config), model, None, config, step=1, stage="bc", update_latest=True)
            checkpoint_dir = resolve_path(config.checkpoint_dir)
            for step in (10, 20, 30, 40, 50):
                save_checkpoint(
                    checkpoint_dir / f"ppo_pool_step_{step:08d}.pt", model, None, config,
                    step=step, stage="ppo_pool", update_latest=False,
                )

            removed = prune_step_checkpoints(config, keep=2)

            self.assertEqual(removed, 3)
            kept = sorted(path.name for path in checkpoint_dir.glob("ppo_pool_step_*.pt"))
            self.assertEqual(kept, ["ppo_pool_step_00000040.pt", "ppo_pool_step_00000050.pt"])
            self.assertTrue(latest_checkpoint_path(config).exists())
            self.assertTrue(bc_final_checkpoint_path(config).exists())

    def test_recency_weights_ramp_from_floor_to_one_and_never_zero(self) -> None:
        from Final_Project.policy_pool import recency_weights

        weights = recency_weights(5, 0.2)
        self.assertEqual(len(weights), 5)
        self.assertAlmostEqual(weights[0], 0.2, places=7)   # oldest == floor
        self.assertAlmostEqual(weights[-1], 1.0, places=7)  # newest == 1.0
        self.assertEqual(weights, sorted(weights))          # monotonically increasing
        self.assertTrue(all(w > 0.0 for w in weights))      # never zero
        self.assertEqual(recency_weights(1, 0.2), [1.0])    # degenerate pool

    def test_sample_pool_recency_favors_recent_but_keeps_old_reachable(self) -> None:
        from Final_Project.policy_pool import sample_pool

        pool = [{"model_id": f"m{i}", "step": i} for i in range(10)]  # sorted oldest->newest
        on = make_config(pool_recency_weighting=True, pool_recency_min_weight=0.2)
        off = make_config(pool_recency_weighting=False)
        rng = np.random.default_rng(0)
        counts_on = [0] * 10
        counts_off = [0] * 10
        for _ in range(8000):
            counts_on[int(sample_pool(pool, on, rng)["model_id"][1:])] += 1
            counts_off[int(sample_pool(pool, off, rng)["model_id"][1:])] += 1
        # Recency-weighted: newer half drawn more than older half, yet the oldest is still reachable.
        self.assertGreater(sum(counts_on[5:]), sum(counts_on[:5]))
        self.assertGreater(counts_on[-1], counts_on[0])
        self.assertGreater(counts_on[0], 0)
        # Switch off must stay (statistically) uniform: newest not meaningfully favored over oldest.
        self.assertLess(abs(counts_off[-1] - counts_off[0]) / 8000.0, 0.05)


class TrainPPOTests(unittest.TestCase):
    def _temp_train_config(self, temp: Path):
        return make_config(
            output_dir=str(temp / "outputs"),
            checkpoint_dir=str(temp / "outputs" / "checkpoints"),
            model_pool_dir=str(temp / "outputs" / "pool"),
            rollout_dir=str(temp / "outputs" / "rollouts"),
            diagnostics_dir=str(temp / "outputs" / "diagnostics"),
            metrics_dir=str(temp / "outputs" / "metrics"),
            cache_dir=str(temp / "outputs" / "cache"),
            total_updates=1,
            num_envs=1,
            num_workers=0,
            device="cpu",
        )

    def test_adaptive_ent_coef_targets_entropy_and_clamps_to_range(self) -> None:
        from Final_Project.train_ppo import adaptive_ent_coef_step, clamp_ent_coef

        config = make_config(
            ent_coef_auto=True,
            ent_coef_min=0.005,
            ent_coef_max=0.03,
            ent_coef_target_entropy=2.0,
            ent_coef_adjust_rate=0.01,
        )
        # Entropy above target lowers the coefficient; below target raises it.
        above = adaptive_ent_coef_step(0.02, 2.5, config)
        below = adaptive_ent_coef_step(0.02, 1.5, config)
        self.assertLess(above, 0.02)
        self.assertGreater(below, 0.02)
        self.assertAlmostEqual(above, 0.02 - 0.01 * (2.5 - 2.0), places=7)
        self.assertAlmostEqual(below, 0.02 - 0.01 * (1.5 - 2.0), places=7)
        # Entropy exactly at target is a no-op.
        self.assertAlmostEqual(adaptive_ent_coef_step(0.017, 2.0, config), 0.017, places=7)
        # Clamping holds the value inside [min, max] from either direction.
        self.assertEqual(adaptive_ent_coef_step(config.ent_coef_min, 100.0, config), config.ent_coef_min)
        self.assertEqual(adaptive_ent_coef_step(config.ent_coef_max, -100.0, config), config.ent_coef_max)
        self.assertEqual(clamp_ent_coef(1.0, config), config.ent_coef_max)
        self.assertEqual(clamp_ent_coef(0.0, config), config.ent_coef_min)

    def test_fake_rollout_can_start_without_a_latest_checkpoint(self) -> None:
        from Final_Project import train_ppo

        class _ReachedFakeRollout(Exception):
            pass

        with tempfile.TemporaryDirectory() as temp_dir:
            config = self._temp_train_config(Path(temp_dir))
            with mock.patch.object(
                train_ppo,
                "create_fake_rollout",
                side_effect=_ReachedFakeRollout,
            ):
                # A fake rollout may start without latest.pt; real PPO paths still require it.
                with self.assertRaises(_ReachedFakeRollout):
                    train_ppo.train(config, "initial", skip_collect=True, fake_rollout=True)

    def test_real_collection_failure_raises_instead_of_silent_partial_training(self) -> None:
        import torch
        from Final_Project.model import Agent
        from Final_Project.policy_pool import latest_checkpoint_path, save_checkpoint
        from Final_Project.train_ppo import train

        with tempfile.TemporaryDirectory() as temp_dir:
            temp = Path(temp_dir)
            config = self._temp_train_config(temp)
            model = Agent(
                input_shape=(config.stack_size, config.frame_height, config.frame_width),
                impala_channels=config.impala_channels,
                hidden_dim=config.hidden_dim,
            )
            optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
            save_checkpoint(latest_checkpoint_path(config), model, optimizer, config, step=0, stage="bc")

            with mock.patch(
                "Final_Project.train_ppo.run_collection",
                return_value=[{"env_index": 0, "last_error": "boom", "saved_path": None}],
            ):
                with self.assertRaises(RuntimeError):
                    train(config, "initial", skip_collect=False, fake_rollout=False)

    def test_zero_score_env_is_tolerated_not_aborted(self) -> None:
        import torch
        from Final_Project import train_ppo
        from Final_Project.model import Agent
        from Final_Project.policy_pool import latest_checkpoint_path, save_checkpoint

        class _ReachedDataset(Exception):
            pass

        with tempfile.TemporaryDirectory() as temp_dir:
            temp = Path(temp_dir)
            config = self._temp_train_config(temp)
            model = Agent(
                input_shape=(config.stack_size, config.frame_height, config.frame_width),
                impala_channels=config.impala_channels,
                hidden_dim=config.hidden_dim,
            )
            optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
            save_checkpoint(latest_checkpoint_path(config), model, optimizer, config, step=0, stage="bc")
            # One env produced point-bounded data; one ran cleanly but scored 0 points (saved_path
            # None, no error). The 0-score env must be tolerated, not abort the whole iteration.
            summaries = [
                {"env_index": 0, "saved_path": str(temp / "good.npy"), "last_error": None, "steps": 9000, "stutter_skipped": 0},
                {"env_index": 1, "saved_path": None, "last_error": None, "steps": 8900, "stutter_skipped": 0},
            ]
            with mock.patch.object(train_ppo, "run_collection", return_value=summaries), mock.patch.object(
                train_ppo, "PPORolloutDataset", side_effect=_ReachedDataset
            ):
                # Reaching dataset construction (the marker) proves the collection check passed.
                with self.assertRaises(_ReachedDataset):
                    train_ppo.train(config, "initial", skip_collect=False, fake_rollout=False)

    def test_real_ppo_rejects_old_latest_without_eligible_pool(self) -> None:
        import torch
        from Final_Project.model import Agent
        from Final_Project.policy_pool import latest_checkpoint_path, save_checkpoint
        from Final_Project.train_ppo import train

        with tempfile.TemporaryDirectory() as temp_dir:
            temp = Path(temp_dir)
            config = self._temp_train_config(temp)
            model = Agent(
                input_shape=(config.stack_size, config.frame_height, config.frame_width),
                impala_channels=config.impala_channels,
                hidden_dim=config.hidden_dim,
            )
            optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
            save_checkpoint(latest_checkpoint_path(config), model, optimizer, config, step=5, stage="ppo_initial")

            with self.assertRaises(RuntimeError):
                train(config, "initial", skip_collect=True, fake_rollout=False)


class BCDatasetTests(unittest.TestCase):
    def _human_dtype(self) -> np.dtype:
        return np.dtype(
            [
                ("frame", np.uint8, (51, 131, 3)),
                ("action_left", np.int16, (3,)),
                ("action_right", np.int16, (3,)),
                ("reward", np.int8, (2,)),
            ]
        )

    def test_human_file_stack_is_continuous_across_score_within_match(self) -> None:
        # Frame stack now resets only at the match (file) boundary, NOT at every point, so a
        # stack taken after a score still includes the pre-score frames.
        from Final_Project.bc_dataset import BehaviorCloningDataset, HumanFile

        with tempfile.TemporaryDirectory() as temp_dir:
            temp = Path(temp_dir)
            data = np.empty(3, dtype=self._human_dtype())
            data["frame"] = np.array([144, 220, 254], dtype=np.uint8)
            data["frame"][0, 0, 0] = np.array([240, 176, 80], dtype=np.uint8)  # paddle at frame 0
            data["frame"][2, 0, 2] = np.array([16, 112, 94], dtype=np.uint8)  # handle at frame 2
            data["action_left"] = 0
            data["action_right"] = 0
            data["reward"] = 0
            data["reward"][1] = np.array([1, -1], dtype=np.int8)  # a point at frame 1 (no longer cuts)
            path = temp / "human.npy"
            np.save(path, data)
            config = make_config(cache_dir=str(temp / "cache"), stack_size=4)
            human_file = HumanFile(path, config)
            dataset = BehaviorCloningDataset(config, files=[path])
            try:
                obs = dataset[2]["obs"].numpy()  # (side 0, t=2), stack -> [frame0, frame0, frame1, frame2]

                # No per-point cut: episode_start is True only at the file/match start.
                self.assertTrue(np.array_equal(human_file.episode_start, np.array([True, False, False])))
                # Frame 0's paddle is IN the stack (would be 0.0 if the score had reset the stack).
                self.assertEqual(float(obs[0, 0, 0]), 1.0)
                self.assertEqual(float(obs[-1, 0, 2]), 0.5)  # frame 2's handle
            finally:
                close_test_memmaps(human_file, dataset)

    def test_discounted_return_and_mask_resets_at_boundaries(self) -> None:
        from Final_Project.rewards import discounted_return_and_mask

        rewards = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
        boundary = np.array([False, True, False, False])

        returns, mask = discounted_return_and_mask(rewards, boundary, gamma=0.9)

        np.testing.assert_allclose(returns, np.array([0.9, 1.0, 0.0, 0.0], dtype=np.float32), rtol=1e-6)
        np.testing.assert_array_equal(mask, np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float32))

    def test_human_file_value_targets_are_monte_carlo_returns(self) -> None:
        from Final_Project.bc_dataset import HumanFile

        with tempfile.TemporaryDirectory() as temp_dir:
            temp = Path(temp_dir)
            length = 6
            data = np.empty(length, dtype=self._human_dtype())
            data["frame"] = np.array([144, 220, 254], dtype=np.uint8)
            data["action_left"] = 0
            data["action_right"] = 0
            data["reward"] = 0
            data["reward"][3] = np.array([1, -1], dtype=np.int8)  # left scores at frame 3
            path = temp / "shape.npy"
            np.save(path, data)
            config = make_config(cache_dir=str(temp / "cache"), score_gamma=0.9)

            human_file = HumanFile(path, config)
            try:
                score_target, score_mask, _shape_target, shape_mask = human_file.value_targets[0]

                np.testing.assert_allclose(
                    score_target[:4], np.array([0.9**3, 0.9**2, 0.9, 1.0], dtype=np.float32), rtol=1e-5
                )
                np.testing.assert_array_equal(score_mask, np.array([1, 1, 1, 1, 0, 0], dtype=np.float32))
                np.testing.assert_array_equal(shape_mask, np.array([1, 1, 1, 1, 0, 0], dtype=np.float32))
            finally:
                close_test_memmaps(human_file)


class CollectRolloutsTests(unittest.TestCase):
    def test_pool_stage_requires_eligible_model_pool(self) -> None:
        import torch
        from Final_Project.collect_rollouts import specs_for_env
        from Final_Project.model import Agent
        from Final_Project.policy_pool import latest_checkpoint_path, save_checkpoint

        with tempfile.TemporaryDirectory() as temp_dir:
            temp = Path(temp_dir)
            config = make_config(
                checkpoint_dir=str(temp / "checkpoints"),
                model_pool_dir=str(temp / "pool"),
                diagnostics_dir=str(temp / "diagnostics"),
            )
            model = Agent(
                input_shape=(config.stack_size, config.frame_height, config.frame_width),
                impala_channels=config.impala_channels,
                hidden_dim=config.hidden_dim,
            )
            optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
            save_checkpoint(latest_checkpoint_path(config), model, optimizer, config, step=0, stage="bc")

            with self.assertRaises(FileNotFoundError):
                specs_for_env(config, "pool", env_index=0, rng=np.random.default_rng(0))

    def test_prune_rollout_runs_deletes_frames_keeps_metadata(self) -> None:
        from Final_Project.collect_rollouts import prune_old_rollout_runs

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir) / "rollouts"
            diagnostics = Path(temp_dir) / "diag"
            dirs = []
            for index in range(4):  # ns suffix encodes age: higher index = newer run
                run = root / f"collect_initial_20260101_000000_{1000 + index}"
                run.mkdir(parents=True)
                np.save(run / "rollout_env_00.npy", np.zeros(3, dtype=np.int8))
                (run / "rollout_env_00.json").write_text("{}", encoding="utf-8")
                (run / "summary.json").write_text("[]", encoding="utf-8")
                dirs.append(run)
            incomplete = diagnostics / "incomplete_rollouts"
            incomplete.mkdir(parents=True)
            for index in range(6):
                np.save(incomplete / f"incomplete_env_{index:02d}.npy", np.zeros(2, dtype=np.int8))
                (incomplete / f"incomplete_env_{index:02d}.json").write_text("{}", encoding="utf-8")
            config = make_config(
                rollout_dir=str(root),
                diagnostics_dir=str(diagnostics),
                cache_dir=str(Path(temp_dir) / "cache"),
                rollout_keep_runs=2,
                num_envs=2,
            )

            pruned = prune_old_rollout_runs(config)

            self.assertEqual(pruned, 2)
            for index, run in enumerate(dirs):
                self.assertEqual((run / "rollout_env_00.npy").exists(), index >= 2, index)
                self.assertTrue((run / "rollout_env_00.json").exists())
                self.assertTrue((run / "summary.json").exists())
            # incomplete tails: keep most recent keep*num_envs = 4 .npy, all .json kept
            remaining_npy = sorted(p.name for p in incomplete.glob("*.npy"))
            self.assertEqual(len(remaining_npy), 4)
            self.assertEqual(len(list(incomplete.glob("*.json"))), 6)

    def test_cleanup_processes_terminates_stuck_worker(self) -> None:
        from Final_Project.collect_rollouts import cleanup_processes

        process = mp.Process(target=sleep_forever)
        process.start()
        forced = cleanup_processes([(0, process)], join_timeout=0.01, terminate_timeout=0.5, kill_timeout=0.5)

        self.assertIn(0, forced)
        self.assertFalse(process.is_alive())


class BenchmarksTests(unittest.TestCase):
    def test_env_capacity_benchmark_overrides_candidate_without_duplicate_kwargs(self) -> None:
        from Final_Project.benchmarks import benchmark_env_capacity

        config = make_config(num_envs=8, collect_seconds=300.0, base_port=6500, worker_id_start=20)
        with mock.patch(
            "Final_Project.benchmarks.run_collection",
            return_value=[{"env_index": 0, "steps": 1, "last_error": None, "saved_path": "x.npy"}],
        ) as mocked:
            rows = benchmark_env_capacity(config, candidates=[1, 2], seconds=0.5)

        self.assertTrue(rows[0]["ok"])
        called_config = mocked.call_args_list[0].args[0]
        second_config = mocked.call_args_list[1].args[0]
        self.assertEqual(called_config.num_envs, 1)
        self.assertEqual(called_config.collect_seconds, 0.5)
        self.assertEqual(called_config.base_port, 6500)
        self.assertEqual(called_config.worker_id_start, 20)
        self.assertFalse(called_config.save_incomplete_diagnostics)
        self.assertEqual(second_config.num_envs, 2)
        self.assertEqual(second_config.worker_id_start, 1020)

    def test_env_capacity_benchmark_rejects_zero_step_workers(self) -> None:
        from Final_Project.benchmarks import benchmark_env_capacity

        config = make_config(num_envs=4, collect_seconds=30.0)
        with mock.patch(
            "Final_Project.benchmarks.run_collection",
            return_value=[
                {"env_index": 0, "steps": 10, "last_error": None},
                {"env_index": 1, "steps": 0, "last_error": None},
                {"env_index": 2, "steps": 0, "last_error": None},
                {"env_index": 3, "steps": 0, "last_error": None},
            ],
        ):
            rows = benchmark_env_capacity(config, candidates=[4], seconds=0.5)

        self.assertFalse(rows[0]["ok"])


class StutterAugmentationTests(unittest.TestCase):
    def test_sample_skip_length_respects_probabilities(self) -> None:
        from Final_Project.collect_rollouts import sample_skip_length

        rng = np.random.default_rng(0)
        self.assertEqual(sample_skip_length((1.0, 0.0, 0.0), rng), 1)
        self.assertEqual(sample_skip_length((0.0, 1.0, 0.0), rng), 2)
        self.assertEqual(sample_skip_length((0.0, 0.0, 1.0), rng), 3)
        self.assertEqual(sample_skip_length((0.0, 0.0, 0.0), rng), 0)
        # With p1=0.5 about half the draws should hold one frame, none should hold 2/3.
        draws = [sample_skip_length((0.5, 0.0, 0.0), rng) for _ in range(4000)]
        self.assertTrue(all(d in (0, 1) for d in draws))
        frac1 = sum(d == 1 for d in draws) / len(draws)
        self.assertTrue(0.45 < frac1 < 0.55, frac1)

    def test_stutter_probs_drawn_in_range_and_capped(self) -> None:
        from Final_Project.collect_rollouts import stutter_probs_for_match

        config = make_config(
            rollout_stutter_skip1_prob_range=[0.1, 0.2],
            rollout_stutter_skip2_prob_range=[0.05, 0.05],  # degenerate range -> exactly 0.05
            rollout_stutter_skip3_prob_range=[0.0, 0.03],
        )
        rng = np.random.default_rng(0)
        for _ in range(200):
            p1, p2, p3 = stutter_probs_for_match(config, rng)
            self.assertTrue(0.1 <= p1 <= 0.2)
            self.assertAlmostEqual(p2, 0.05, places=6)
            self.assertTrue(0.0 <= p3 <= 0.03)
        # Cap: ranges summing above 0.95 are scaled down below 1.
        capped = make_config(
            rollout_stutter_skip1_prob_range=[0.6, 0.6],
            rollout_stutter_skip2_prob_range=[0.6, 0.6],
            rollout_stutter_skip3_prob_range=[0.0, 0.0],
        )
        p1, p2, p3 = stutter_probs_for_match(capped, np.random.default_rng(1))
        self.assertLessEqual(p1 + p2 + p3, 0.95 + 1e-9)

    def test_clean_env_count_is_fixed_size_random_subset(self) -> None:
        from Final_Project.collect_rollouts import clean_env_indices

        # Stutter disabled -> no clean envs.
        off = make_config(num_envs=16, rollout_stutter_enabled=False, rollout_stutter_clean_env_count=4, rollout_selfplay_env_count=0)
        self.assertEqual(clean_env_indices(off, 16, run_nonce=123), frozenset())
        # count == 0 -> no clean envs even with stutter on.
        zero = make_config(num_envs=16, rollout_stutter_enabled=True, rollout_stutter_clean_env_count=0, rollout_selfplay_env_count=0)
        self.assertEqual(clean_env_indices(zero, 16, run_nonce=123), frozenset())
        # count == 4 -> exactly 4 distinct in-range envs.
        on = make_config(num_envs=16, rollout_stutter_enabled=True, rollout_stutter_clean_env_count=4, rollout_selfplay_env_count=0)
        chosen = clean_env_indices(on, 16, run_nonce=123)
        self.assertEqual(len(chosen), 4)
        self.assertTrue(set(chosen) <= set(range(16)))
        # count >= num_envs -> every env clean.
        allc = make_config(num_envs=16, rollout_stutter_enabled=True, rollout_stutter_clean_env_count=99, rollout_selfplay_env_count=0)
        self.assertEqual(clean_env_indices(allc, 16, run_nonce=123), frozenset(range(16)))
        # All workers in one run agree: same (seed, run_nonce) -> identical set, no IPC needed.
        self.assertEqual(clean_env_indices(on, 16, run_nonce=777), clean_env_indices(on, 16, run_nonce=777))

    def test_clean_env_set_is_fixed_count_random_and_rotates_across_runs(self) -> None:
        # The clean set must be a FIXED-size random subset that re-rolls each run (constant
        # clean/stutter split round-to-round -> low metric variance, while which envs are clean
        # rotates). Drive it across many run nonces and assert: exactly `count` clean every run, the
        # set is not frozen (many distinct sets), and every env is picked sometimes but not always at
        # roughly count/num_envs frequency.
        from Final_Project.collect_rollouts import clean_env_indices, run_nonce_from_output_dir

        n_envs, n_runs, count = 16, 300, 4
        cfg = make_config(num_envs=n_envs, rollout_stutter_enabled=True, rollout_stutter_clean_env_count=count, rollout_selfplay_env_count=0)
        per_env = [0] * n_envs
        sets = []
        for r in range(1, n_runs + 1):
            nonce = run_nonce_from_output_dir(f"collect_pool_20260628_000000_{r * 1000003}")
            chosen = clean_env_indices(cfg, n_envs, nonce)
            self.assertEqual(len(chosen), count)  # constant split every run
            for e in chosen:
                per_env[e] += 1
            sets.append(chosen)
        # Not frozen: the clean set takes many distinct values across runs.
        self.assertGreater(len(set(sets)), n_runs // 2)
        # Each env is chosen sometimes but not always, ~count/n_envs of the time.
        expected = count / n_envs
        for e in range(n_envs):
            self.assertTrue(0 < per_env[e] < n_runs, (e, per_env[e]))
            self.assertTrue(abs(per_env[e] / n_runs - expected) < 0.08, (e, per_env[e] / n_runs))

    def test_selfplay_envs_fixed_count_rotating_and_disjoint_from_clean(self) -> None:
        # Latest-vs-latest self-play envs: exactly `rollout_selfplay_env_count` per run, chosen at
        # random from (seed, run_nonce) (identical across a run's workers, rotating run-to-run), and
        # the clean set is always drawn from the REMAINING envs (disjoint: self-play envs are clean
        # by construction and must not consume clean slots).
        from Final_Project.collect_rollouts import (
            clean_env_indices,
            run_nonce_from_output_dir,
            selfplay_env_indices,
        )

        n_envs = 16
        cfg = make_config(
            num_envs=n_envs,
            rollout_stutter_enabled=True,
            rollout_stutter_clean_env_count=2,
            rollout_selfplay_env_count=8,
        )
        per_env = [0] * n_envs
        sets = []
        for r in range(1, 201):
            nonce = run_nonce_from_output_dir(f"collect_pool_20260703_000000_{r * 1000003}")
            selfplay = selfplay_env_indices(cfg, n_envs, nonce)
            clean = clean_env_indices(cfg, n_envs, nonce)
            self.assertEqual(len(selfplay), 8)                      # fixed count every run
            self.assertEqual(len(clean), 2)                          # 2 clean among the pool envs
            self.assertEqual(selfplay & clean, frozenset())          # always disjoint
            self.assertTrue(clean <= (frozenset(range(n_envs)) - selfplay))
            # workers agree: same (seed, nonce) -> same sets, no IPC needed
            self.assertEqual(selfplay, selfplay_env_indices(cfg, n_envs, nonce))
            for e in selfplay:
                per_env[e] += 1
            sets.append(selfplay)
        self.assertGreater(len(set(sets)), 100)                      # rotates, not frozen
        for e in range(n_envs):
            self.assertTrue(0 < per_env[e] < 200, (e, per_env[e]))   # every env self-plays sometimes
        # Edge cases: 0 -> disabled; >= num_envs -> all envs; clean then has no envs left.
        off = make_config(num_envs=n_envs, rollout_selfplay_env_count=0)
        self.assertEqual(selfplay_env_indices(off, n_envs, 123), frozenset())
        allsp = make_config(
            num_envs=n_envs, rollout_stutter_enabled=True,
            rollout_stutter_clean_env_count=2, rollout_selfplay_env_count=99,
        )
        self.assertEqual(selfplay_env_indices(allsp, n_envs, 123), frozenset(range(n_envs)))
        self.assertEqual(clean_env_indices(allsp, n_envs, 123), frozenset())

    def test_specs_for_env_selfplay_trains_both_sides_of_latest(self) -> None:
        # force_selfplay=True in the pool stage must return latest-vs-latest with BOTH train flags
        # set, WITHOUT touching the opponent pool (the same config raises without force_selfplay
        # because the pool is empty -- proving self-play envs never consume a pool draw).
        import torch
        from Final_Project.collect_rollouts import specs_for_env
        from Final_Project.model import Agent
        from Final_Project.policy_pool import save_checkpoint

        with tempfile.TemporaryDirectory() as temp_dir:
            temp = Path(temp_dir)
            config = make_config(
                checkpoint_dir=str(temp / "checkpoints"),
                model_pool_dir=str(temp / "pool"),
                diagnostics_dir=str(temp / "diagnostics"),
            )
            model = Agent(
                input_shape=(config.stack_size, config.frame_height, config.frame_width),
                impala_channels=config.impala_channels,
                hidden_dim=config.hidden_dim,
            )
            optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
            save_checkpoint(temp / "ckpt.pt", model, optimizer, config, step=1, stage="ppo_pool", update_latest=True)

            rng = np.random.default_rng(0)
            left, right, train_left, train_right = specs_for_env(config, "pool", 0, rng, force_selfplay=True)
            self.assertEqual(left["checkpoint_path"], right["checkpoint_path"])  # latest vs latest
            self.assertTrue(train_left and train_right)                          # both sides trained
            with self.assertRaises(FileNotFoundError):                           # pool empty: normal env would need a pool draw
                specs_for_env(config, "pool", 0, rng, force_selfplay=False)

    def test_fold_held_reward_preserves_score_and_done(self) -> None:
        from Final_Project.collect_rollouts import fold_held_reward

        # decision record: non-scoring, not done; held frame scores for the left side.
        prev = (
            "frame", "aL", "aR",
            np.array([0, 0], dtype=np.int8),  # reward
            False,                            # done
            True, False, True, "lp", "sv", "shv",
        )
        folded = fold_held_reward(prev, np.array([1, 0], dtype=np.int8), done=True)
        self.assertTrue(np.array_equal(folded[3], np.array([1, 0], dtype=np.int8)))  # score carried
        self.assertTrue(folded[4])                                                    # done carried
        self.assertEqual(folded[0], "frame")        # frame/actions/meta untouched
        self.assertEqual(folded[5:], prev[5:])
        self.assertEqual(len(folded), len(prev))

    def test_folding_conserves_total_reward_over_a_streak(self) -> None:
        from Final_Project.collect_rollouts import fold_held_reward

        # One non-scoring decision record, then three held frames; the last held frame scores left.
        record = ("f", "aL", "aR", np.array([0, 0], dtype=np.int8), False, True, False, True, "lp", "sv", "shv")
        held_rewards = [np.array([0, 0], np.int8), np.array([0, 0], np.int8), np.array([1, 0], np.int8)]
        for reward in held_rewards:
            record = fold_held_reward(record, reward, done=False)
        total_step_reward = np.array([0, 0]) + sum(np.asarray(r, dtype=int) for r in held_rewards)
        self.assertTrue(np.array_equal(np.asarray(record[3], dtype=int), total_step_reward))  # nothing lost
        self.assertTrue(np.array_equal(record[3], np.array([1, 0], dtype=np.int8)))  # stays a valid one-hot


class NumpyInferTests(unittest.TestCase):
    def test_numpy_forward_matches_torch(self) -> None:
        import torch
        from Final_Project.model import Agent
        from Final_Project.speed_test.numpy_infer import NumpyAgent

        config = make_config()
        agent = Agent(
            input_shape=(config.stack_size, config.frame_height, config.frame_width),
            impala_channels=config.impala_channels,
            hidden_dim=config.hidden_dim,
        )
        agent.eval()
        with tempfile.TemporaryDirectory() as temp_dir:
            npz = Path(temp_dir) / "w.npz"
            np.savez(npz, **{k: v.detach().numpy().astype(np.float32) for k, v in agent.state_dict().items()})
            npa = NumpyAgent(npz, blas_threads=0)
            obs = np.random.default_rng(0).standard_normal(
                (config.stack_size, config.frame_height, config.frame_width)
            ).astype(np.float32)
            with torch.inference_mode():
                out = agent.forward(torch.from_numpy(obs)[None])
            n_logits, n_score, n_shape = npa.forward(obs)
            self.assertLess(float(np.abs(out["logits"][0].numpy() - n_logits).max()), 1e-3)
            self.assertLess(abs(float(out["score_value"][0]) - n_score), 1e-3)
            self.assertLess(abs(float(out["shape_value"][0]) - n_shape), 1e-3)


if __name__ == "__main__":
    unittest.main()
