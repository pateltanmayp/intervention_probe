"""Collect pi0.5 episodes in RoboLab with policy features and early stopping (needs scripts/feature_server.py).

Same flags as RoboLab's policies/pi0_family/run.py, plus --window and --feature-every.
Next to RoboLab's run_<k>.hdf5 and videos, each episode gets:

    features_<k>.npz  one row per policy call, every --feature-every steps (5 = 3 Hz).
                      Only calls with executed=1 drive the robot; the others only read features.
    stop_<k>.json     present if the episode was ended early: once the live labeler
                      (label_events.py) finds a failure not recovered within --window seconds.

    cd third_party/RoboLab && .venv/bin/python ../../scripts/collect.py --task BananaInBowlTask \
        --num-runs 20 --headless --init-pose-noise 0.02 --seed 1 --output-folder-name collect/BananaInBowlTask_s1
"""

import argparse
import json
import os
import sys
import traceback

import cv2  # noqa: F401 -- must be imported before isaaclab
from isaaclab.app import AppLauncher

sys.path[:0] = [os.getcwd(), os.path.dirname(os.path.abspath(__file__))]  # RoboLab root, this folder

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--policy", default="pi05")
parser.add_argument("--remote-host", default="localhost")
parser.add_argument("--remote-port", type=int, default=8000)
parser.add_argument("--window", type=float, default=10.0, help="W: seconds to wait for a recovery before stopping")
parser.add_argument("--feature-every", type=int, default=5, help="steps between policy calls (15 Hz control)")

from robolab.eval.runner import add_common_eval_args, run_evaluation  # noqa: E402

add_common_eval_args(parser)
AppLauncher.add_app_launcher_args(parser)
args, _ = parser.parse_known_args()
args.enable_cameras = True
simulation_app = AppLauncher(args).app

import numpy as np  # noqa: E402
import robolab.constants  # noqa: E402
import torch  # noqa: E402

from label_events import FPS, label_episode, target_and_container  # noqa: E402
from policies.pi0_family.client import Pi0DroidJointposClient  # noqa: E402
from robolab.constants import get_output_dir  # noqa: E402
from robolab.eval.episode import run_episode  # noqa: E402
from robolab.registrations.droid.auto_env_registrations_jointpos import auto_register_droid_envs  # noqa: E402

robolab.constants.ENABLE_SUBTASK_PROGRESS_CHECKING = args.enable_subtask  # as run.py does
auto_register_droid_envs(task_dirs=args.task_dirs, task=args.task)


class FeatureClient(Pi0DroidJointposClient):
    """Queries the server every `every` steps and saves each response's features."""

    def __init__(self, every, **kw):
        super().__init__(**kw)
        self.every = every
        self.rows, self.step, self.episode = [], 0, None

    def prepare_episode(self, episode_idx, instruction):
        self.rows, self.step, self.episode = [], 0, episode_idx
        return super().prepare_episode(episode_idx, instruction)

    def infer(self, obs, instruction, *, env_id=0):
        assert env_id == 0, "one env per process"
        x = self._extract_observation(obs, env_id=0)
        refresh = self._needs_refresh(0)
        if refresh or self.step % self.every == 0:
            r = self._query_server(self._pack_request(x, instruction))
            self.rows.append({"step": self.step, "executed": refresh, "state": np.r_[x["joint_position"], x["gripper_position"]],
                              "infer_ms": r["policy_timing"]["infer_ms"],
                              **{k: r[k] for k in ("hidden_mean", "hidden_tokens", "prefix_mean", "chunks")}})
            if refresh:
                self._set_chunk(0, self._postprocess_chunk(self._unpack_response(r)))
        self.step += 1
        return {"action": self._next_action(0), "viz": None}

    def reset(self, *, env_id=None):
        if self.rows:
            np.savez(os.path.join(get_output_dir(), f"features_{self.episode}.npz"),
                     **{k: np.stack([row[k] for row in self.rows]) for k in self.rows[0]})
            self.rows = []
        super().reset(env_id=env_id)


def flat(tree, prefix=""):
    out = {}
    for k, v in tree.items():
        if isinstance(v, dict):
            out.update(flat(v, f"{prefix}{k}/"))
        elif isinstance(v, torch.Tensor):
            out[prefix + k] = v.cpu().numpy()
    return out


def early_stop_runner(env, env_cfg, episode, client, **kw):
    """RoboLab's run_episode, labelling the episode live once per second and ending it
    (as a timeout) when a failure has gone unrecovered for W seconds."""
    env.recorder_manager.set_flush_interval(0)  # keep the whole episode in memory for the labeler
    with open(os.path.join(get_output_dir(), "env_cfg.json")) as f:
        target, container = target_and_container(json.load(f)["subtasks"])
    step, n = env.step, [0]

    def stepped(actions):
        out = step(actions)
        n[0] += 1
        if n[0] % FPS == 0 and n[0] >= args.window * FPS and not env._frozen_envs[0]:
            lab = label_episode(flat(env.recorder_manager.get_episode(0).data), target, container, False, args.window)
            if lab["failure_t"] is not None and n[0] - round(lab["failure_t"] * FPS) >= args.window * FPS:
                with open(os.path.join(get_output_dir(), f"stop_{episode}.json"), "w") as f:
                    json.dump({"stop_step": n[0], "window": args.window, **lab}, f)
                env.episode_length_buf[0] = env.max_episode_length - 1  # the next step times out
        return out

    env.step = stepped
    try:
        return run_episode(env, env_cfg, episode, client, **kw)
    finally:
        del env.step


def main():
    make = lambda a: FeatureClient(args.feature_every, remote_host=a.remote_host, remote_port=a.remote_port,
                                   policy_variant=a.policy)
    run_evaluation(args, policy=args.policy, client_factory=make, episode_runner=early_stop_runner)
    simulation_app.close()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        simulation_app.close()
        sys.exit(1)
