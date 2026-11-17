#!/usr/bin/env python3
"""Replay logged LIBERO-10 rollouts and record BDDL goal predicates per frame.

Mirrors ``openpi/examples/libero/visualize_actions_v2.py``: same init state and
warm-up, the same preview-then-restore of each 10-action chunk (physics only,
no rendering), then the first ``REPLAN_STEPS`` actions executed. Replayed robot
state is compared to the logged ``raw.npz`` states to check the replay is faithful.

Run with the openpi LIBERO venv (Python 3.8)::

    GLIBC_TUNABLES=glibc.rtld.execstack=2 MUJOCO_GL=egl \\
    PYTHONPATH=$HOME/openpi/third_party/libero:$HOME/openpi/examples/libero \\
    PYTHONDONTWRITEBYTECODE=1 ~/openpi/examples/libero/.venv/bin/python \\
        replay_sim_labels.py --runs <run_dir> [...] --out-dir <dir>
"""

import argparse
import json
from pathlib import Path

import numpy as np
from libero.libero import benchmark
from libero.libero.envs import OffScreenRenderEnv
from utils.project_actions import safe_env_step
from utils.project_actions_orig import (
    prepare_env_for_replay,
    reset_controllers,
    restore_viz_state,
    snapshot_viz_state,
    step_for_viz_replay,
)
from utils.uncertainty_log import robot_state
from visualize_actions_v2 import (
    LIBERO_DUMMY_ACTION,
    MAX_STEPS_BY_TASK,
    NUM_STEPS_WAIT,
    REPLAN_STEPS,
    SUCCESS_HOLD_STEPS,
    quat2axisangle,
)


def make_env(run_dir: Path):
    """Env at the run's initial state after warm-up. Returns ``(env, obs, meta)``.
    Cameras are not rendered on every step; use ``env.env.sim.render`` when needed."""
    meta = json.loads((run_dir / "TaskText.json").read_text())
    task_id = int(meta["task_id"])
    suite = benchmark.get_benchmark_dict()[meta["suite_name"]]()
    env = OffScreenRenderEnv(bddl_file_name=suite.get_task_bddl_file_path(task_id), use_camera_obs=False)
    init_states = suite.get_task_init_states(task_id)
    obs = env.set_init_state(init_states[int(meta["episode_id"]) % len(init_states)])
    for _ in range(NUM_STEPS_WAIT):
        obs, _, _, _ = env.step(LIBERO_DUMMY_ACTION)
    return env, obs, meta


def predicates(env):
    inner = env.env
    goal = inner.parsed_problem["goal_state"]
    return [" ".join(state) for state in goal], [bool(inner._eval_predicate(state)) for state in goal]


def object_positions(env) -> dict:
    inner = env.env
    return {name: inner.sim.data.body_xpos[bid].round(5).tolist() for name, bid in inner.obj_body_id.items()}


def preview(env, chunk) -> None:
    """The recorder steps through the whole chunk for its overlay video, then restores."""
    snap = snapshot_viz_state(env)
    restore_viz_state(env, snap)
    prepare_env_for_replay(env)
    for action in chunk:
        step_for_viz_replay(env, action)
    restore_viz_state(env, snap)
    prepare_env_for_replay(env)
    try:
        reset_controllers(env)
    except Exception:
        pass


def execute(env, chunk, obs, streak):
    """One replan as the recorder does it. Returns ``(obs, streak, ended)``;
    the episode succeeds once ``streak >= SUCCESS_HOLD_STEPS``."""
    if env.env.done:
        prepare_env_for_replay(env)
    preview(env, chunk)
    for action in chunk[:REPLAN_STEPS]:
        result = safe_env_step(env, action)
        if result is None:
            return obs, 0, True
        obs, _, step_done, _ = result
        streak = streak + 1 if step_done else 0
        if streak >= SUCCESS_HOLD_STEPS:
            return obs, streak, True
    return obs, streak, False


def replay(run_dir: Path) -> dict:
    raw = np.load(run_dir / "raw.npz")
    env, obs, meta = make_env(run_dir)
    task_id = int(meta["task_id"])
    names, frames, positions, state_err = None, [], [], []
    streak = 0
    for step, chunk in enumerate(raw["executed_chunks"]):
        if env.env.done:
            prepare_env_for_replay(env)
        state_err.append(float(np.abs(robot_state(obs, quat2axisangle) - raw["states"][step]).max()))
        names, values = predicates(env)
        frames.append(values)
        positions.append(object_positions(env))
        obs, streak, ended = execute(env, chunk, obs, streak)
        if ended:
            break
    env.close()
    return {
        "run": run_dir.name,
        "task_id": task_id,
        "logged_verdict": run_dir.name.split("_")[1],
        "replay_verdict": "SCS" if streak >= SUCCESS_HOLD_STEPS else "FLR",
        "max_steps": MAX_STEPS_BY_TASK[task_id],
        "num_logged_frames": int(len(raw["states"])),
        "num_replayed_frames": len(frames),
        "max_state_err": max(state_err),
        "state_err_per_frame": state_err,
        "predicates": names,
        "predicate_per_frame": frames,
        "object_pos_per_frame": positions,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", type=Path, nargs="+", required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for run_dir in args.runs:
        res = replay(run_dir)
        (args.out_dir / f"{run_dir.name}.json").write_text(json.dumps(res))
        print(
            f"{res['run']}: verdict logged={res['logged_verdict']} replay={res['replay_verdict']} | "
            f"frames {res['num_replayed_frames']}/{res['num_logged_frames']} | "
            f"max robot-state error {res['max_state_err']:.2e}",
            flush=True,
        )


if __name__ == "__main__":
    main()
