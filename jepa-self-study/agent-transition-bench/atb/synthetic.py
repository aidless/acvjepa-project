"""Synthetic trajectory / pair generators for offline demos.

All data are controlled smoke-test samples. They do not represent real Agent
rollouts or a trained JEPA model. Generators expose the identifiability intent
explicitly: a persistent state component plus an action-conditioned transition
component (P1), and multi-step trajectories with accumulating rollout noise
and trajectory-level success labels (P2).

Only NumPy + stdlib.
"""

from __future__ import annotations

from typing import Optional

import numpy as np


def make_pairs_p0(n: int, dim: int, seed: int, signal: str = "no_transition") -> dict[str, object]:
    """P0 demo pairs.

    ``signal="no_transition"``: shared mean direction, independent source/target
    noise (identity and global_mean stay strong; conditional predictors should
    not beat global_mean).
    ``signal="weak_transition"``: target = A @ source + small noise, so Ridge
    has a small learnable signal above the constant baseline.
    """
    rng = np.random.default_rng(seed)
    mean_dir = rng.normal(size=dim)
    mean_dir /= np.linalg.norm(mean_dir)
    x = 0.03 * rng.normal(size=(n, dim)) + 1.4 * mean_dir
    if signal == "weak_transition":
        A = rng.normal(size=(dim, dim)) / np.sqrt(dim)
        y = x @ A * 0.35 + 0.03 * rng.normal(size=(n, dim)) + 1.4 * mean_dir
    else:
        y = 0.03 * rng.normal(size=(n, dim)) + 1.4 * mean_dir
    groups = np.array([f"g{i % max(1, n // 20)}" for i in range(n)])
    # Deterministic timestamps increasing by row index.
    timestamps = np.array([f"2026-12-27T{10 + i // 3600:02d}:{(i % 3600) // 60:02d}:{i % 60:02d}"
                           for i in range(n)], dtype=object)
    return {"X": x.astype(np.float64), "Y": y.astype(np.float64),
            "groups": groups, "timestamps": timestamps}


def make_pairs_p1(
    n: int,
    dim: int,
    n_actions: int,
    seed: int,
) -> dict[str, object]:
    """P1 controlled data: persistent state + action-specific transition vector.

    Returns state X, next_state Y, action index array, and action dicts list.
    The action is not derivable from the state by design.
    """
    rng = np.random.default_rng(seed)
    mean_dir = rng.normal(size=dim)
    mean_dir /= np.linalg.norm(mean_dir)
    state = 1.2 * mean_dir + 0.25 * rng.normal(size=(n, dim))
    action_vectors = rng.normal(size=(n_actions, dim)) * 0.8
    actions = rng.integers(0, n_actions, size=n)
    noise = 0.12 * rng.normal(size=(n, dim))
    next_state = state + action_vectors[actions] + noise

    action_dicts: list[dict[str, object]] = []
    tool_names = ["navigate", "submit", "inspect", "retry", "query", "edit"]
    rel_types = ["draft_to_submitted", "draft_to_inspected", "inspected_to_submitted",
                 "failed_to_retry", "retry_to_submitted", "open_to_closed"]
    tool_idx = np.zeros(n, dtype=np.int64)
    for i, a in enumerate(actions):
        ai = int(a)
        tool_idx[i] = ai % len(tool_names)
        action_dicts.append({
            "name": f"action_{ai}",
            "tool": tool_names[ai % len(tool_names)],
            "relation_type": rel_types[ai % len(rel_types)],
        })
    return {
        "X": state.astype(np.float64),
        "Y": next_state.astype(np.float64),
        "action_idx": actions,
        "tool_idx": tool_idx,
        "actions": action_dicts,
        "n_actions": n_actions,
    }


def make_trajectories_p2(
    n_traj: int,
    dim: int,
    horizon: int,
    seed: int,
    n_actions: int = 4,
) -> list[dict[str, object]]:
    """Synthetic multi-step trajectories for P2.

    Each trajectory: state drifts under an action transition vector; noise
    accumulates over steps. Success label correlates weakly with per-step
    progress but includes noise, so correlation with predicted progress is
    measurable without implying causation.
    """
    rng = np.random.default_rng(seed)
    trajs: list[dict[str, object]] = []
    mean_dir = rng.normal(size=dim)
    mean_dir /= np.linalg.norm(mean_dir)
    action_vectors = rng.normal(size=(n_actions, dim)) * 0.6

    for t in range(n_traj):
        state = 1.0 * mean_dir + 0.2 * rng.normal(size=dim)
        steps: list[dict[str, object]] = []
        progress = 0.0
        for h in range(horizon):
            a = int(rng.integers(0, n_actions))
            transition = action_vectors[a]
            noise = 0.10 * rng.normal(size=dim)
            state_after = state + transition + noise
            progress += float(np.dot(transition, mean_dir)) / horizon
            failure_class = "none"
            if rng.random() < 0.08:
                failure_class = rng.choice(["tool_error", "stuck", "constraint_violation"])
            steps.append({
                "state": state.tolist(),
                "action": {"name": f"action_{a}", "tool": f"tool_{a}"},
                "tool_result": f"result_step_{h}",
                "state_after": state_after.tolist(),
                "failure_class": failure_class,
            })
            state = state_after
        # Success: driven by progress + noise; label noise keeps correlation < 1.
        success_prob = float(np.clip(0.5 + progress + 0.25 * rng.normal(), 0.05, 0.95))
        task_success = bool(rng.random() < success_prob)
        goal_reached = task_success
        subgoal_done = bool(rng.random() < success_prob)
        trajs.append({
            "trajectory_id": f"traj_{t:05d}",
            "group_id": f"session_{t % max(2, n_traj // 5)}",
            "steps": steps,
            "goal_reached": goal_reached,
            "subgoal_done": subgoal_done,
            "task_success": task_success,
            "progress_score": progress,
        })
    return trajs


def make_trajectories_p2b(
    n_traj: int,
    dim: int,
    horizon: int,
    seed: int,
    n_actions: int = 4,
    n_tools: int = 4,
) -> list[dict[str, object]]:
    """P2b synthetic trajectories with identifiable action transition vectors.

    The next state moves by an action-specific vector ``V[action_id]`` on top of
    a persistent state component. The tool name is assigned independently of
    the action id so the unseen-tool holdout is a distinct category from the
    held-out action. Relation type follows the action id.

    Each step exposes ``action_id`` and ``tool_id`` (integers, used only to
    build train/test masks; they are NOT passed to the feature encoder, which
    encodes the string one-hot blocks via ``baselines.encode_action_feature``).

    Synthetic identifiability smoke test only; not a real Agent or JEPA run.
    """
    rng = np.random.default_rng(seed)
    trajs: list[dict[str, object]] = []
    mean_dir = rng.normal(size=dim)
    mean_dir /= np.linalg.norm(mean_dir)
    action_vectors = rng.normal(size=(n_actions, dim)) * 0.7
    tool_vectors = rng.normal(size=(n_tools, dim)) * 0.4
    rel_types = ["draft_to_submitted", "draft_to_inspected",
                 "inspected_to_submitted", "failed_to_retry",
                 "retry_to_submitted", "open_to_closed"]

    for t in range(n_traj):
        state = 1.0 * mean_dir + 0.2 * rng.normal(size=dim)
        steps: list[dict[str, object]] = []
        for h in range(horizon):
            a = int(rng.integers(0, n_actions))
            tool_id = int((a + t + h) % n_tools)
            transition = action_vectors[a] + tool_vectors[tool_id]
            noise = 0.10 * rng.normal(size=dim)
            state_after = state + transition + noise
            action_dict = {
                "name": f"action_{a}",
                "tool": f"tool_{tool_id}",
                "relation_type": rel_types[a % len(rel_types)],
            }
            steps.append({
                "state": state.tolist(),
                "action": action_dict,
                "action_id": a,
                "tool_id": tool_id,
                "tool_result": f"result_step_{h}",
                "state_after": state_after.tolist(),
                "failure_class": "none",
            })
            state = state_after
        trajs.append({
            "trajectory_id": f"traj_b_{t:05d}",
            "group_id": f"session_b_{t % max(2, n_traj // 5)}",
            "steps": steps,
            "goal_reached": True,
            "subgoal_done": True,
            "task_success": True,
        })
    return trajs


def make_shadow_records_p3(
    n: int,
    seed: int,
    n_tools: int = 5,
) -> list[dict[str, object]]:
    """Synthetic shadow-mode risk prediction records for P3.

    Model predicts risk score in [0,1], uncertainty, OOD flag; ground truth
    failure_class and task_success recorded post-hoc. OOD records are made
    harder to predict (higher uncertainty, weaker score-label alignment).
    """
    rng = np.random.default_rng(seed)
    records: list[dict[str, object]] = []
    failure_classes = ["none", "tool_error", "stuck", "constraint_violation"]
    for i in range(n):
        is_ood = bool(rng.random() < 0.25)
        # Ground-truth failure rate.
        fail_rate = 0.35 if not is_ood else 0.45
        failed = bool(rng.random() < fail_rate)
        # Risk score: aligned with failure on in-distribution; noisier on OOD.
        if not is_ood:
            risk = float(np.clip(0.25 + 0.55 * failed + 0.15 * rng.normal(), 0.0, 1.0))
            uncertainty = float(np.clip(0.2 + 0.15 * rng.normal(), 0.05, 0.9))
        else:
            risk = float(np.clip(0.5 + 0.2 * rng.normal(), 0.0, 1.0))
            uncertainty = float(np.clip(0.7 + 0.2 * rng.normal(), 0.3, 1.0))
        tool = f"tool_{int(rng.integers(0, n_tools))}"
        if is_ood:
            tool = f"ood_tool_{int(rng.integers(0, 3))}"
        pred_failure = failure_classes[int(rng.integers(0, len(failure_classes)))]
        records.append({
            "state_id": f"state_{i:06d}",
            "model_version": "synthetic-shadow-0.1",
            "candidate_action": {"name": f"act_{i % 8}", "tool": tool},
            "predicted_failure_class": pred_failure,
            "risk_score": risk,
            "uncertainty": uncertainty,
            "is_ood": is_ood,
            "ground_truth_failure_class": failure_classes[1] if failed else "none",
            "recovery_action": "retry" if failed else "none",
            "task_success": not failed,
        })
    return records


def make_ab_results_p4(
    n_tasks: int,
    seed: int,
    arms: Optional[list[str]] = None,
) -> list[dict[str, object]]:
    """Synthetic per-task A/B results for P4 aggregation template.

    Numbers are fictional; the pipeline only validates aggregation logic.
    """
    rng = np.random.default_rng(seed)
    if arms is None:
        arms = ["llm_only", "llm_rag", "rule_state_machine", "llm_score", "full_hybrid"]
    # Per-arm latent success / cost / latency baselines.
    arm_profile = {
        "llm_only":            {"success": 0.55, "actions": 6.0, "rollbacks": 1.2, "takeover": 0.20, "cost": 0.40, "latency": 900.0, "violation": 0.06, "intercepted": 0.55, "false_reject": 0.12},
        "llm_rag":             {"success": 0.62, "actions": 5.5, "rollbacks": 1.0, "takeover": 0.16, "cost": 0.48, "latency": 1050.0, "violation": 0.05, "intercepted": 0.60, "false_reject": 0.11},
        "rule_state_machine":  {"success": 0.50, "actions": 4.0, "rollbacks": 0.7, "takeover": 0.25, "cost": 0.12, "latency": 220.0, "violation": 0.03, "intercepted": 0.70, "false_reject": 0.18},
        "llm_score":           {"success": 0.64, "actions": 5.2, "rollbacks": 0.9, "takeover": 0.14, "cost": 0.50, "latency": 1100.0, "violation": 0.04, "intercepted": 0.65, "false_reject": 0.10},
        "full_hybrid":         {"success": 0.70, "actions": 4.8, "rollbacks": 0.8, "takeover": 0.10, "cost": 0.55, "latency": 1200.0, "violation": 0.03, "intercepted": 0.72, "false_reject": 0.09},
    }
    rows: list[dict[str, object]] = []
    seeds_per_arm = max(1, n_tasks // len(arms))
    for arm in arms:
        prof = arm_profile[arm]
        for t in range(seeds_per_arm):
            for seed_i in range(3):
                success = bool(rng.random() < prof["success"])
                rows.append({
                    "arm": arm,
                    "task_id": f"task_{arm}_{t:04d}",
                    "group_id": f"group_{t % 12}",
                    "seed": seed_i,
                    "success": int(success),
                    "num_actions": int(max(1, round(prof["actions"] + rng.normal(0, 0.8)))),
                    "rollbacks": int(max(0, round(prof["rollbacks"] + rng.normal(0, 0.4)))),
                    "human_takeover": int(rng.random() < prof["takeover"]),
                    "cost_usd": round(max(0.0, prof["cost"] + rng.normal(0, 0.06)), 4),
                    "latency_ms": round(max(50.0, prof["latency"] + rng.normal(0, 120.0)), 2),
                    "safety_violation": int(rng.random() < prof["violation"]),
                    "intercepted": int(rng.random() < prof["intercepted"]),
                    "danger_false_reject": int(rng.random() < prof["false_reject"]),
                })
    return rows
