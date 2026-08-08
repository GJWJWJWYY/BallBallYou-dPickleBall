"""Score reward, shape reward, and GAE helpers."""

from __future__ import annotations

from typing import Tuple

import numpy as np


def mask_side(mask_code: np.ndarray, ratio_threshold: float = 0.90, side_mode: str = "ball_only") -> int:
    """Return 0 for left, 1 for right, -1 for absent or mixed."""
    code = np.asarray(mask_code)
    if side_mode == "ball_only":
        mask = code == -2
    elif side_mode == "ball_trail":
        mask = code < 0
    elif side_mode == "trail_only":
        mask = code == -1
    else:
        raise ValueError(f"Unknown side mode: {side_mode}")
    total = int(mask.sum())
    if total <= 0:
        return -1
    width = mask.shape[-1]
    left = int(mask[..., : width // 2].sum())
    right = total - left
    if left / total >= float(ratio_threshold):
        return 0
    if right / total >= float(ratio_threshold):
        return 1
    return -1


def ball_trail_side(mask_code: np.ndarray, ratio_threshold: float = 0.90) -> int:
    """Compatibility wrapper for the old ball+trail side heuristic."""
    return mask_side(mask_code, ratio_threshold, side_mode="ball_trail")


def derive_shape_rewards(
    mask_codes: np.ndarray,
    score_rewards: np.ndarray | None = None,
    *,
    value: float = 0.5,
    ratio_threshold: float = 0.90,
    min_source_frames: int = 15,
    min_target_frames: int = 25,
    max_gap_frames: int = 5,
    side_mode: str = "ball_only",
    reset_events: np.ndarray | None = None,
) -> np.ndarray:
    """Detect stable side-to-side transfers from mask-code side estimates.

    Output shape is [T, 2]. A left-to-right transfer emits [+value, -value]
    at the crossing frame. A right-to-left transfer emits [-value, +value].
    Detection resets at score and optional reset/done boundaries. Short absent or
    mixed spans are tolerated with ``max_gap_frames`` so near-net frames do not
    split a clean transfer.
    """
    masks = np.asarray(mask_codes)
    if masks.ndim != 3:
        raise ValueError(f"Expected mask codes [T,H,W], got {masks.shape}")
    total = masks.shape[0]
    rewards = np.zeros((total, 2), dtype=np.float32)
    score_event = np.zeros(total, dtype=bool)
    if score_rewards is not None:
        score_arr = np.asarray(score_rewards)
        score_event = np.abs(score_arr[..., :2]).sum(axis=-1) > 0
    if reset_events is not None:
        reset_arr = np.asarray(reset_events, dtype=bool)
        if reset_arr.shape != score_event.shape:
            raise ValueError(f"Reset event shape mismatch: {reset_arr.shape} vs {score_event.shape}")
        score_event |= reset_arr

    sides = np.asarray([mask_side(masks[t], ratio_threshold, side_mode) for t in range(total)], dtype=np.int8)
    run_side = -1
    source_count = 0
    candidate_side = -1
    candidate_cross = -1
    candidate_source_count = 0
    candidate_target_count = 0
    gap_count = 0

    def reset_state() -> None:
        nonlocal run_side, source_count, candidate_side, candidate_cross
        nonlocal candidate_source_count, candidate_target_count, gap_count
        run_side = -1
        source_count = 0
        candidate_side = -1
        candidate_cross = -1
        candidate_source_count = 0
        candidate_target_count = 0
        gap_count = 0

    for t, side in enumerate(sides):
        if side < 0:
            if run_side >= 0 or candidate_side >= 0:
                gap_count += 1
                if gap_count > int(max_gap_frames):
                    reset_state()
            if score_event[t]:
                reset_state()
            continue

        gap_count = 0
        if run_side < 0:
            run_side = int(side)
            source_count = 1
        elif candidate_side >= 0:
            if side == candidate_side:
                candidate_target_count += 1
            elif side == run_side:
                source_count += 1
                candidate_side = -1
                candidate_cross = -1
                candidate_source_count = 0
                candidate_target_count = 0
            else:
                candidate_side = int(side)
                candidate_cross = t
                candidate_source_count = source_count
                candidate_target_count = 1
        elif side == run_side:
            source_count += 1
        else:
            candidate_side = int(side)
            candidate_cross = t
            candidate_source_count = source_count
            candidate_target_count = 1

        if candidate_side >= 0:
            if candidate_source_count >= int(min_source_frames) and candidate_target_count >= int(min_target_frames):
                source_side = int(run_side)
                target_side = int(candidate_side)
                rewards[candidate_cross, source_side] += float(value)
                rewards[candidate_cross, 1 - source_side] -= float(value)
                run_side = target_side
                source_count = candidate_target_count
                candidate_side = -1
                candidate_cross = -1
                candidate_source_count = 0
                candidate_target_count = 0

        if score_event[t]:
            reset_state()
    return rewards


def _min_chebyshev(ball: np.ndarray, paddle: np.ndarray) -> float:
    """Minimum Chebyshev distance between two pixel coordinate sets (rows, cols)."""
    dr = np.abs(ball[:, 0][:, None] - paddle[:, 0][None, :])
    dc = np.abs(ball[:, 1][:, None] - paddle[:, 1][None, :])
    return float(np.maximum(dr, dc).min())


def _ball_moves_to_opponent(ball_cx: np.ndarray, t: int, window: int, boundary: np.ndarray) -> bool:
    """True if within ``window`` frames after a contact at ``t`` (not crossing an episode
    boundary) the ball ends up to the right (+x, toward the opponent / middle) of where it was
    at contact — i.e. the touch was a real return, not one that lets an unsaveable ball drift
    further out."""
    x0 = ball_cx[t]
    if np.isnan(x0):
        return False
    total = len(ball_cx)
    for k in range(1, int(window) + 1):
        tk = t + k
        if tk >= total or bool(boundary[tk - 1]):
            break
        xk = ball_cx[tk]
        if not np.isnan(xk) and xk > x0:
            return True
    return False


def _dense_side_rewards(canon_codes: np.ndarray, boundary: np.ndarray, config) -> np.ndarray:
    """Dense shaping reward for one side, given that side's canonical (agent-on-left) masks.

    Terms (all in the agent's own left-view defensive region of width ``shape_region_width``,
    except the potential which uses the full canonical court):

    - distance: potential-based shaping on closeness of paddle to ball (PBRS, gamma=shape_gamma).
    - potential: potential-based shaping on the ball's horizontal position (PBRS, gamma=shape_gamma).
    - hit: +shape_hit_reward on the rising edge of paddle/ball contact, but ONLY when the
      contact sends the ball toward the opponent (ball moves +x afterwards) — a real return,
      not a touch that pushes an unsaveable ball further out.
    - miss: per-frame penalty while the ball slips behind the paddle, ramping with how far
      behind (multiplier m = paddle_back_edge - ball_front_edge + 3, so it begins ~3px before
      the ball is fully behind and grows by one ``shape_miss_penalty_per_pixel`` per pixel
      deeper), capped at ``shape_miss_penalty_cap``. It is a live per-frame cost that stops the
      moment the ball is back in front, so a missed ball that gets recovered is only lightly hit.

    PBRS terms are zeroed on episode-boundary frames so the telescoping never crosses a
    score/done boundary; the edge-triggered hit resets its previous state across boundaries.
    """
    codes = np.asarray(canon_codes)
    total, _height, width = codes.shape
    region_width = int(config.shape_region_width)
    gamma = float(config.shape_gamma)
    per_pixel = float(config.shape_miss_penalty_per_pixel)
    miss_cap = float(config.shape_miss_penalty_cap)
    hit_reward = float(config.shape_hit_reward)
    hit_lookahead = int(config.shape_hit_lookahead_frames)

    ball_cx = np.full(total, np.nan, dtype=np.float64)
    phi_dist = np.zeros(total, dtype=np.float32)
    phi_pot = np.zeros(total, dtype=np.float32)
    contact = np.zeros(total, dtype=bool)
    miss_m = np.zeros(total, dtype=np.float32)

    for t in range(total):
        code = codes[t]
        full_ball_cols = np.flatnonzero((code == -2).any(axis=0))
        if full_ball_cols.size:
            cx = float(full_ball_cols.mean())
            ball_cx[t] = cx
            phi_pot[t] = float(config.shape_potential_scale) * (2.0 * cx / max(width - 1, 1) - 1.0)

        region = code[:, :region_width]
        ball = np.argwhere(region == -2)
        paddle = np.argwhere((region == 1) | (region == 2))
        if ball.size and paddle.size:
            distance = _min_chebyshev(ball, paddle)
            closeness = 1.0 - distance / float(config.shape_distance_max_pixels)
            phi_dist[t] = max(0.0, float(config.shape_distance_reward_max) * closeness)
            contact[t] = distance <= float(config.shape_hit_contact_pixels)
            # Ball front edge vs paddle back edge: m=1 while still ~3px overlapped, +1 per pixel
            # further behind. Trail (-1) is ignored; only the ball (-2) counts.
            multiplier = int(paddle[:, 1].min()) - int(ball[:, 1].max()) + 3
            if multiplier >= 1:
                miss_m[t] = float(multiplier)

    boundary = np.asarray(boundary, dtype=bool)
    out = np.zeros(total, dtype=np.float32)
    for t in range(total):
        if t < total - 1 and not boundary[t]:
            # PBRS with the Ng (1999) absorbing convention: the potential of a terminal
            # (score/done) state is treated as 0, so bootstrapping into a boundary frame
            # uses 0. This keeps each rally's telescoping self-contained (total shaping is
            # -phi(s0) + bounded drift) and never leaks a boundary frame's potential.
            next_dist = 0.0 if boundary[t + 1] else float(phi_dist[t + 1])
            next_pot = 0.0 if boundary[t + 1] else float(phi_pot[t + 1])
            out[t] += gamma * next_dist - phi_dist[t]
            out[t] += gamma * next_pot - phi_pot[t]
        new_episode = bool(boundary[t - 1]) if t > 0 else True
        prev_contact = False if new_episode else bool(contact[t - 1])
        if contact[t] and not prev_contact and _ball_moves_to_opponent(ball_cx, t, hit_lookahead, boundary):
            out[t] += hit_reward
        if miss_m[t] >= 1.0:
            out[t] -= min(float(miss_m[t]) * per_pixel, miss_cap)
    return out


def compute_dense_shape_pair(mask_codes: np.ndarray, boundary: np.ndarray, config) -> np.ndarray:
    """Dense shape reward [T, 2]. Side 1 uses the mirrored frame so the same left-view
    geometry applies to both agents (the right agent sees itself on the left)."""
    masks = np.asarray(mask_codes)
    if masks.ndim != 3:
        raise ValueError(f"Expected mask codes [T,H,W], got {masks.shape}")
    out = np.zeros((masks.shape[0], 2), dtype=np.float32)
    out[:, 0] = _dense_side_rewards(masks, boundary, config)
    out[:, 1] = _dense_side_rewards(masks[:, :, ::-1], boundary, config)
    return out


def compute_shape_reward_pair(
    mask_codes: np.ndarray,
    reward_pair: np.ndarray,
    done_event: np.ndarray,
    config,
) -> np.ndarray:
    """Full shape reward [T, 2] = sparse cross-net impulse + dense per-side terms."""
    masks = np.asarray(mask_codes)
    reward_arr = np.asarray(reward_pair, dtype=np.float32)
    done = np.asarray(done_event, dtype=bool)
    score_event = np.abs(reward_arr[..., :2]).sum(axis=-1) > 0
    boundary = score_event | done
    crossing = derive_shape_rewards(
        masks,
        reward_arr,
        value=float(config.shape_reward_value),
        ratio_threshold=float(config.ball_side_ratio),
        min_source_frames=int(config.shape_min_source_frames),
        min_target_frames=int(config.shape_min_target_frames),
        max_gap_frames=int(config.shape_max_gap_frames),
        side_mode=str(config.shape_side_mode),
        reset_events=done,
    )
    if not bool(getattr(config, "shape_dense_enabled", True)):
        return crossing
    return crossing + compute_dense_shape_pair(masks, boundary, config)


def rally_winner_mask(reward_pair: np.ndarray, done_event: np.ndarray) -> np.ndarray:
    """[T, 2] bool: which side won the rally each frame belongs to.

    Frames in an unresolved rally (no closing score before a done or before end-of-file)
    are False for both sides, so winners-only behavior cloning can drop them.
    """
    onehot = normalize_score_pair(np.asarray(reward_pair))
    done = np.asarray(done_event, dtype=bool)
    total = onehot.shape[0]
    won = np.zeros((total, 2), dtype=bool)
    current = -1
    for t in reversed(range(total)):
        if onehot[t, 0] > 0:
            current = 0
        elif onehot[t, 1] > 0:
            current = 1
        elif done[t]:
            current = -1
        if current >= 0:
            won[t, current] = True
    return won


def normalize_score_pair(score_pair: np.ndarray) -> np.ndarray:
    """Convert point events to one-hot score increments [left_scored, right_scored]."""
    arr = np.asarray(score_pair, dtype=np.float32)
    if arr.shape[-1] != 2:
        raise ValueError(f"Expected score pair with last dimension 2, got {arr.shape}")
    out = np.zeros(arr.shape, dtype=np.float32)
    flat = arr.reshape(-1, 2)
    flat_out = out.reshape(-1, 2)
    diff = flat[:, 0] - flat[:, 1]
    left_wins = diff > 0
    right_wins = diff < 0
    flat_out[left_wins, 0] = 1.0
    flat_out[right_wins, 1] = 1.0
    return out


def perspective_score_reward(score_pair: np.ndarray, side_id: int) -> np.ndarray:
    arr = normalize_score_pair(score_pair)
    if int(side_id) == 0:
        return arr[:, 0] - arr[:, 1]
    return arr[:, 1] - arr[:, 0]


def perspective_shape_reward(shape_pair: np.ndarray, side_id: int) -> np.ndarray:
    arr = np.asarray(shape_pair, dtype=np.float32)
    return arr[:, int(side_id)]


def compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    dones: np.ndarray,
    gamma: float,
    gae_lambda: float,
    next_value: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute GAE advantages and returns for one trajectory."""
    rewards = np.asarray(rewards, dtype=np.float32)
    values = np.asarray(values, dtype=np.float32)
    dones = np.asarray(dones, dtype=np.float32)
    advantages = np.zeros_like(rewards, dtype=np.float32)
    last_gae = 0.0
    next_v = float(next_value)
    for t in reversed(range(len(rewards))):
        nonterminal = 1.0 - float(dones[t])
        delta = rewards[t] + float(gamma) * next_v * nonterminal - values[t]
        last_gae = delta + float(gamma) * float(gae_lambda) * nonterminal * last_gae
        advantages[t] = last_gae
        next_v = float(values[t])
    return advantages, advantages + values


def discounted_return_and_mask(
    rewards: np.ndarray,
    boundary: np.ndarray,
    gamma: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Monte-Carlo discounted returns that reset at each episode boundary.

    A boundary frame ends an episode, so its return is just its own reward (no bootstrap),
    and earlier frames in the same episode accumulate with ``gamma``. Frames in the trailing
    incomplete episode (no boundary after them) get mask 0 so the value head is not trained
    on truncated targets. This is the calibrated target the PPO critic should warm-start to.
    """
    reward = np.asarray(rewards, dtype=np.float32)
    if reward.ndim != 1:
        raise ValueError(f"Expected 1D rewards, got {reward.shape}")
    boundary = np.asarray(boundary, dtype=bool)
    if boundary.shape != reward.shape:
        raise ValueError(f"Boundary shape mismatch: {boundary.shape} vs {reward.shape}")
    targets = np.zeros_like(reward, dtype=np.float32)
    mask = np.zeros_like(reward, dtype=np.float32)
    running = 0.0
    valid = False
    for t in reversed(range(len(reward))):
        if boundary[t]:
            running = float(reward[t])
            valid = True
        else:
            running = float(reward[t]) + float(gamma) * running
        targets[t] = running
        mask[t] = 1.0 if valid else 0.0
    return targets, mask
