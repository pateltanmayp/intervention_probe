#!/usr/bin/env python3
"""Counterfactual π0.5 rollouts from the states of a logged LIBERO-10 run.

The run is replayed as in ``replay_sim_labels.py``. At each checkpoint frame the
sim state is saved, the policy is rolled out from it ``--rollouts`` times with
the task's full replan budget, and the state is restored before the replay
continues. Per frame the output stores the replans each rollout needed to
succeed (null on failure) and the replay's robot-state error against the log.
Reruns top up frames that have fewer than ``--rollouts`` outcomes.

Needs a policy server (``~/openpi/.venv/bin/python scripts/serve_policy.py --env LIBERO``)
and the same environment as ``replay_sim_labels.py``.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from openpi_client.websocket_client_policy import WebsocketClientPolicy
from replay_sim_labels import execute, make_env
from utils.project_actions_orig import (
    prepare_env_for_replay,
    reset_controllers,
    restore_viz_state,
    snapshot_viz_state,
)
from utils.uncertainty_log import robot_state
from visualize_actions_v2 import MAX_STEPS_BY_TASK, SUCCESS_HOLD_STEPS, build_observation, quat2axisangle


CAMERAS = ("agentview", "robot0_eye_in_hand")
IMAGE_SIZE = 500  # what the recorder rendered and sent to the policy


def policy_input(env, obs, prompt):
    sim = env.env.sim
    images = {f"{cam}_image": sim.render(camera_name=cam, width=IMAGE_SIZE, height=IMAGE_SIZE) for cam in CAMERAS}
    return build_observation({**obs, **images}, prompt)


def rollout(env, policy, prompt, obs, budget):
    streak = 0
    for i in range(budget):
        chunk = np.asarray(policy.infer(policy_input(env, obs, prompt))["actions"])
        obs, streak, ended = execute(env, chunk, obs, streak)
        if ended:
            return i + 1 if streak >= SUCCESS_HOLD_STEPS else None
    return None


def run(run_dir: Path, frames, num_rollouts, policy, out_path: Path) -> None:
    raw = np.load(run_dir / "raw.npz")
    env, obs, meta = make_env(run_dir)
    budget = MAX_STEPS_BY_TASK[int(meta["task_id"])]
    res = json.loads(out_path.read_text()) if out_path.exists() else {
        "run": run_dir.name, "budget": budget, "outcomes": {}, "state_err": {}
    }
    todo = {f for f in frames if len(res["outcomes"].get(str(f), [])) < num_rollouts}
    streak = 0
    for step, chunk in enumerate(raw["executed_chunks"]):
        if not todo:
            break
        if env.env.done:
            prepare_env_for_replay(env)
        if step in todo:
            todo.discard(step)
            snap = snapshot_viz_state(env)
            outcomes = res["outcomes"].setdefault(str(step), [])
            res["state_err"][str(step)] = float(np.abs(robot_state(obs, quat2axisangle) - raw["states"][step]).max())
            start = time.time()
            while len(outcomes) < num_rollouts:
                restore_viz_state(env, snap)
                reset_controllers(env)
                outcomes.append(rollout(env, policy, meta["task_instruction"], obs, budget))
            restore_viz_state(env, snap)
            reset_controllers(env)
            out_path.write_text(json.dumps(res))
            print(f"{run_dir.name} frame {step}: {outcomes} ({time.time() - start:.0f}s)", flush=True)
        obs, streak, ended = execute(env, chunk, obs, streak)
        if ended:
            break
    env.close()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--frames", type=int, nargs="*", help="Checkpoint frames (default: every --stride frames).")
    p.add_argument("--stride", type=int, default=3)
    p.add_argument("--rollouts", type=int, default=8)
    p.add_argument("--port", type=int, default=8000)
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    num_frames = len(np.load(args.run / "raw.npz")["states"])
    frames = args.frames if args.frames else range(0, num_frames, args.stride)
    policy = WebsocketClientPolicy("localhost", args.port)
    run(args.run, frames, args.rollouts, policy, args.out_dir / f"{args.run.name}.json")


if __name__ == "__main__":
    main()
