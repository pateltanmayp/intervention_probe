"""Study-condition runner based on ``pi.py``.

Study arms are selected with ``MODE=sec_base|1|2|3|policy``. The task prompt is
fixed for the whole session with ``PROMPT="..."`` (no per-episode retyping),
except ``MODE=sec_base`` where ``PROMPT`` is optional. Episodes land under
``data_study/cond{MODE}/`` (``cond_policy`` for ``MODE=policy``).
Optional ``PATH=name`` redirects saves to ``data_study/<name>/`` instead.

Session (all modes except sec_base): auto-home → short-press B = ep_start →
episode → long-press B / ``f`` (or tape end) = ep_stop → auto-home → short B
for next. Stroop ON only between ep_start and ep_stop (unless SEC=0).
Right A dismisses Stroop answers during an episode.

  MODE=sec_base  No robot / cameras / rgb. Words appear immediately for
                 unlimited practice. Long-press B (or type ``f``) starts the
                 scored 15-X block (or early B / ``f`` to stop). PROMPT optional.
  MODE=1         Full teleop only; AR ghost chunks off. Always ``pi.record=rgb``
                 (ZED MP4 + JPEG sidecars).
  MODE=2         Policy with B-tap intervention; Enter, long B, or ``f`` =
                 ep_stop (saves, homes, waits). ``t`` starts the next episode.
                 Always ``pi.record=rgb``. Episodes land in
                 ``data_study/<PATH>/<YYYYMMDD_HHMMSS>/``.
  MODE=3         Like MODE=2, but terminal ``m`` *or* the live collection
                 discriminator takes over (B hands back). Discriminator scores
                 each policy ``hidden_final`` (see intervention_franka/Inference).
                 Always ``pi.record=rgb``.
  MODE=policy    Unattended ``pi.py`` — no headset required. Short-press A
                 (or terminal ``f``/``m``) starts; long B / ``f`` ends. No
                 human takeover. Always ``pi.record=rgb``.
  LOG=outcome    Prompt success/fail/delete in the terminal after each episode
                 (MODE=1/2/3/policy). Enter deletes the episode.
  CKPT=1|2|3|all MODE=policy only. Fine-tuned marker checkpoints under
                 ``~/amandasj/inference/ckpt/`` (1=cond1_gpos_both, 2=cond2_gpos_both,
                 3=cond3_gpos_both). ``CKPT=all`` blindly shuffles among all three
                 with balanced episode counts; one GPU hot-swaps weights between
                 episodes (``serve_all.sh`` / ``switch_serve.sh``). Omit or any
                 other value → pretrained pi05_droid. Single CKPT=N:
                 ``~/amandasj/inference/serve.sh condN_gpos``.
  PATH=name      Optional. Save episodes under ``data_study/<name>/`` instead of
                 ``data_study/cond…``.
  DISC=0|1       MODE=3 only. Live discriminator on by default; DISC=0 disables.
  SEC=0          Disable Stroop secondary task for modes 1/2/3/policy
                 (default SEC=1). MODE=sec_base always keeps Stroop on.
                 Teleop / policy / alarms unchanged; no Stroop canvas or sounds.
  CAMERAS=0      Skip ZED cameras (joints-only recording). Default still
                 requires ZED for rgb study modes.
  EXTERIOR=d415  MODE=policy only. Feed π0.5's third-person view from the
                 RealSense D415 instead of the ZED 2i. Wrist stays the ZED-M.
                 The recorded third-person video is the D415 frame. Default
                 EXTERIOR=zed.
  ACTION=jointpos  MODE=policy or MODE=2. The policy server runs a joint-position
                 model (pi05_droid_jointpos or a fine-tune of it). The client
                 commands its absolute joint targets, each step capped at
                 max_joint_delta. Default ACTION=jointvel is the pi05_droid
                 velocity checkpoint. Serve the matching server before
                 starting this client; MODE=2 stops on the first chunk if the
                 server's model does not match ACTION=.
  ZOOM=1.5       Center-crop the third-person frame before it is resized for
                 the policy. 1 is the full frame (default). 2 keeps the middle
                 half of the width and height. Camera mp4s stay full
                 resolution. ``*_policy_exterior.mp4`` and
                 ``*_policy_wrist.mp4`` are the exact 224×224 images passed
                 to the policy, one frame per inference.
  TIMEOUT=30     MODE=policy only. Seconds before an episode auto-ends and is
                 marked a failure if Ctrl-C was not pressed. Default 30.
  AR_GHOSTS=0    Disable AR policy/preview ghost projection (MODE=1 already off).
  Logs default ON: STUDY_TELEOP_LOG, STUDY_DISC_LOG, AR_TELEOP_DEBUG (set =0 to quiet).
  Quest HUD capture default ON (adb screenrecord → episode/quest_recording/);
  QUEST_RECORD=0 disables.

    # Policy server (hidden states required for MODE=3 discriminator):
    OPENPI_LOG_HIDDEN=1 uv run scripts/serve_policy.py --env DROID
    # ... add --samples 6 to also save the failure detector's features
    # (episode_*_policy_features.npz; policy control only, not preview chunks)

    # Fine-tuned eval (serve matching ckpt, then run):
    ~/amandasj/inference/serve.sh cond1_gpos
    uv run python pi_study.py MODE=policy CKPT=1 PATH=eval_cond1 LOG=outcome \\
      PROMPT="put the marker on the plate"

    # Blind balanced eval across all three gpos fine-tunes:
    ~/amandasj/inference/serve_all.sh
    uv run python pi_study.py MODE=policy CKPT=all PATH=eval_blind LOG=outcome \\
      PROMPT="put the marker on the plate"

    # MODE=3 study (disc + clutch logs + teleop debug all default on):
    SEC=1 uv run python pi_study.py MODE=3 PROMPT="pick up the cup"

    # Quiet logs / disc-only-m / no Quest capture:
    STUDY_TELEOP_LOG=0 STUDY_DISC_LOG=0 AR_TELEOP_DEBUG=0 QUEST_RECORD=0 \\
      uv run python pi_study.py MODE=3 DISC=0 PROMPT="pick up the cup"
"""

import contextlib
import dataclasses
import os
import select
import shutil
import signal
import subprocess
import threading
import time
import sys
import termios
import tty
from pathlib import Path
import json



import cv2

import numpy as np

from openpi_client import image_tools
from openpi_client import websocket_client_policy

from clear_franka.config import ConfigDict, load_app_config, study_save_dir

from clear_franka.operator_input import OperatorCommand, make_operator_input
from clear_franka.teleop_gestures import (
    ROBOT_STALE_LOCK_S,
    RobotLocked,
    UNDO_A_DOUBLE_PRESS_S,
    seat_teleop_after_clutch_undo,
    wait_for_a_unlock,
)
from clear_franka.teleop_motion import (
    fine_motion_velocity_scale,
    limit_joint_step,
    local_working_volume_scale,
    split_yaw_about_z,
    study_takeover_limits,
    yaw_to_wrist_sign,
)
from clear_franka.recorder import TrajectoryRecorder
from clear_franka.path_tape import (
    enter_gate_enabled,
    enter_stop_requested,
    instrument_gripper,
    instrument_tracker_session,
    start_enter_stop_watch,
    tape_begin_episode,
    tape_finish_episode,
    wait_for_enter,
)
from clear_franka import repro as repro_log
from clear_franka.utils import LoopRatePrinter

from clutch_undo import ClutchUndoManager, segment_max_joint_step_for_dt

from clear_franka.franka import (
    DEFAULT_JOINT_VELOCITY_LIMITS,
    DEFAULT_LOWER_JOINT_LIMITS,
    DEFAULT_UPPER_JOINT_LIMITS,
    stop_tracker_motion,
)

# --- AR_VIZ IMPORTS (viz-only: live joints + π ghost on Quest) ---
try:
    from ar_viz_hook import publish_step
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent / "ar_viz"))
    from ar_viz_hook import publish_step

def _ensure_display() -> None:
    """ensure successful display UI for camera feeds"""
    os.environ.setdefault("DISPLAY", ":1")
    xa = Path(f"/run/user/{os.getuid()}/gdm/Xauthority")
    if xa.is_file() and os.access(xa, os.R_OK):
        os.environ.setdefault("XAUTHORITY", str(xa))

    dejavu = Path("/usr/share/fonts/truetype/dejavu")
    qt = (
        Path(sys.prefix)
        / "lib"
        / f"python{sys.version_info.major}.{sys.version_info.minor}"
        / "site-packages"
        / "cv2"
        / "qt"
    )
    if dejavu.is_dir() and qt.is_dir():
        fonts = qt / "fonts"
        fonts.mkdir(parents=True, exist_ok=True)
        for name in ("DejaVuSans.ttf", "DejaVuSans-Bold.ttf", "DejaVuSansMono.ttf"):
            src, dst = dejavu / name, fonts / name
            if src.is_file() and not dst.exists():
                with contextlib.suppress(OSError):
                    dst.symlink_to(src)


# OpenCV's GUI is Qt5. Choose the platform *before* importing cv2:
#   SHOW on  → ensure DISPLAY=:1 + XAUTHORITY (like run.sh), then xcb
#   SHOW off → offscreen (avoids hard-abort when no window is wanted)
_show_boot = os.environ.get("SHOW", os.environ.get("show", "1")).strip().lower()
_show_requested_boot = _show_boot not in ("", "0", "false", "no")
if _show_requested_boot:
    _ensure_display()
    os.environ.setdefault("QT_QPA_PLATFORM", "xcb")
else:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

RESET_LONG_PRESS_S = 0.8  # grip (LEFT) hold on the Quest controller
# Robotiq native units: 0 = fully open, 255 = fully closed. The DROID gripper
# action shares that direction.
GRIPPER_MAX_POSITION = 255
POLICY_IMAGE_SIZE = 224


def _env_flag(name: str, *, default: bool = True) -> bool:
    """Env bool: unset → ``default``; ``0/false/no/off`` → False; else True."""
    raw = os.environ.get(name)
    if raw is None or str(raw).strip() == "":
        return bool(default)
    return str(raw).strip().lower() not in ("0", "false", "no", "off")


# Fine-tuned marker policies for MODE=policy CKPT=1|2|3|all.
# Single: ~/amandasj/inference/serve.sh cond{N}   (default port 8000)
# Blind:  ~/amandasj/inference/serve_all.sh       (ports 8001/8002/8003)
_STUDY_CKPT_ROOT = Path(
    os.environ.get(
        "STUDY_CKPT_ROOT",
        str(Path.home() / "amandasj" / "inference" / "ckpt"),
    )
).expanduser()
_STUDY_CKPT_MAP: dict[int, tuple[str, str]] = {
    1: ("cond1_gpos", "cond1_gpos_both"),
    2: ("cond2_gpos", "cond2_gpos_both"),
    3: ("cond3_gpos", "cond3_gpos_both"),
}
# CKPT=all hot-swaps on a single port (one ~16GB GPU cannot hold 3× pi05).
# Blind pool: all three cond*_gpos_both checkpoints.
_STUDY_CKPT_ALL_IDS: tuple[int, ...] = (1, 2, 3)
_STUDY_CKPT_SWAP_PORT = int(os.environ.get("STUDY_CKPT_PORT", "8000"))
_STUDY_CKPT_SWITCH_SH = Path(
    os.environ.get(
        "STUDY_CKPT_SWITCH_SH",
        str(Path.home() / "amandasj/inference/switch_serve.sh"),
    )
).expanduser()


def _study_ckpt_all_label() -> str:
    return "/".join(_STUDY_CKPT_MAP[i][0] for i in _STUDY_CKPT_ALL_IDS)


def _hot_swap_study_ckpt(ckpt_id: int, *, port: int) -> None:
    """Kill/restart serve_marker for cond{ckpt_id} on ``port`` (no console leak)."""
    import subprocess

    cond = _STUDY_CKPT_MAP[ckpt_id][0]
    script = _STUDY_CKPT_SWITCH_SH
    if not script.is_file():
        raise SystemExit(f"CKPT=all needs {script} (missing)")
    if not os.access(script, os.X_OK):
        raise SystemExit(f"CKPT=all: {script} is not executable")
    print("  [ckpt] preparing next episode…", flush=True)
    try:
        subprocess.run(
            [str(script), cond, str(port)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
    except subprocess.CalledProcessError as exc:
        err = (exc.stderr or "").strip()
        raise SystemExit(
            f"CKPT=all: failed to load next policy on :{port}\n{err}"
        ) from exc
    print("  [ckpt] ready", flush=True)


def _home_policy_reset(
    robot,
    reset_joint_config,
    *,
    gripper=None,
    gripper_meta: dict | None = None,
    max_width_m: float = 0.085,
) -> None:
    """Home to the study reset pose, retrying Franka acceleration reflexes.

    A cold start (or a leftover controller) often aborts the first JointMotion
    with joint_motion_generator_acceleration_discontinuity. Stop, recover, and
    retry more slowly before giving up.

    When ``gripper`` is given, open the jaw to ``open_width_m`` (or ``max_width_m``)
    before the joint motion so homing always ends fingers-open.
    """
    from franky import JointMotion, JointState, JointStopMotion

    if gripper is not None:
        meta = dict(gripper_meta or {})
        meta.setdefault("max_width_m", float(max_width_m))
        open_w = float(meta.get("open_width_m", meta["max_width_m"]))
        with contextlib.suppress(Exception):
            gripper.move_width(
                open_w,
                speed=int(meta.get("gripper_speed", 255)),
                force=int(meta.get("gripper_force", 50)),
                wait=False,
                max_width_m=float(meta["max_width_m"]),
            )
            # print(f"  [home] opening gripper ({open_w:.3f} m)", flush=True)

    last_exc: Exception | None = None
    for factor in (0.08, 0.04, 0.02):
        with contextlib.suppress(Exception):
            robot.move(JointStopMotion(), asynchronous=False)
        with contextlib.suppress(Exception):
            robot.recover_from_errors()
        time.sleep(0.5)
        with contextlib.suppress(Exception):
            robot.join_motion(1.0)
        try:
            # print(f"  [home] moving to reset (dynamics={factor})", flush=True)
            robot.move(
                JointMotion(
                    JointState(reset_joint_config),
                    relative_dynamics_factor=factor,
                ),
                asynchronous=False,
            )
            robot.join_motion(5)
            return
        except Exception as exc:
            last_exc = exc
            print(
                f"  [home] aborted ({exc}); recovering and retrying",
                flush=True,
            )
            with contextlib.suppress(Exception):
                robot.recover_from_errors()
            time.sleep(0.8)
    raise RuntimeError(
        "homing failed after retries (Franka reflex). Unlock/recover the arm, then restart."
    ) from last_exc


def resolve_study_ckpt(ckpt_id: int | None) -> dict:
    """Resolve CKPT=1|2|3 to a local fine-tune, or pretrained defaults.

    Returns a dict used for logging / metadata. ``id`` is None for pretrained.
    """
    if ckpt_id is None or ckpt_id not in _STUDY_CKPT_MAP:
        return {
            "id": None,
            "cond": None,
            "dir_name": None,
            "path": None,
            "name": "pi05_droid",
            "config": "pi05_droid",
            "label": "pretrained_pi05_droid",
            "port": None,
        }
    cond, dir_name = _STUDY_CKPT_MAP[ckpt_id]
    path = _STUDY_CKPT_ROOT / dir_name
    if not path.is_dir() or not (path / "params").is_dir():
        raise SystemExit(
            f"CKPT={ckpt_id} expects checkpoint at {path} (with params/), "
            f"but it is missing. See ~/amandasj/inference/RUN_MANIFEST.md."
        )
    return {
        "id": ckpt_id,
        "cond": cond,
        "dir_name": dir_name,
        "path": path,
        "name": f"pi05_marker_{cond}_both",
        "config": f"pi05_marker_{cond}_both",
        "label": dir_name,
        "port": _STUDY_CKPT_SWAP_PORT if ckpt_id is not None else None,
    }


class BalancedCkptChooser:
    """Pick among ckpt ids at random, always from the current minimum count.

    Keeps episode totals within 1 of each other (balanced round-robin with
    random tie-breaks), so a blind ``CKPT=all`` session stays even.
    """

    def __init__(
        self, ids: tuple[int, ...] = _STUDY_CKPT_ALL_IDS, *, seed: int | None = None
    ):
        import random as _random

        self.ids = tuple(ids)
        self.counts = {i: 0 for i in self.ids}
        self._rng = _random.Random(seed)

    def next(self) -> int:
        min_c = min(self.counts.values())
        candidates = [i for i, c in self.counts.items() if c == min_c]
        return self._rng.choice(candidates)

    def record(self, ckpt_id: int) -> None:
        if ckpt_id not in self.counts:
            self.counts[ckpt_id] = 0
        self.counts[ckpt_id] += 1

    def unrecord(self, ckpt_id: int) -> None:
        """Undo a count (e.g. operator deleted the episode)."""
        if ckpt_id in self.counts and self.counts[ckpt_id] > 0:
            self.counts[ckpt_id] -= 1

    def summary(self) -> str:
        return "/".join(str(self.counts[i]) for i in self.ids)


def parse_study_argv(argv: list[str] | None = None):
    """Split MODE=/PROMPT=/LOG=/PATH=/DISC=/CKPT=/SEC=/CAMERAS=/ZOOM=/TIMEOUT= from ordinary config KEY=VALUE overrides."""
    if argv is None:
        argv = sys.argv[1:]
    mode: int | str | None = None
    prompt = None
    log_outcome = False
    path_name: str | None = None
    disc_override: bool | None = None
    ckpt_raw: str | None = None
    sec_raw: str | None = None
    cameras_raw: str | None = None
    exterior_raw: str | None = None
    zoom_raw: str | None = None
    action_raw: str | None = None
    timeout_raw: str | None = None
    overrides = []
    for arg in argv:
        if arg.startswith("MODE="):
            raw = arg.split("=", 1)[1].strip().strip("\"'")
            raw_lower = raw.lower()
            if raw_lower == "policy":
                mode = "policy"
            elif raw_lower in ("sec_base", "0"):
                mode = "sec_base"
            elif raw.isdigit() and int(raw) in (1, 2, 3):
                mode = int(raw)
            else:
                raise SystemExit(
                    f"MODE must be sec_base, 1, 2, 3, or policy, got {arg!r}")
        elif arg.startswith("PROMPT="):
            prompt = arg.split("=", 1)[1]
            if (prompt.startswith('"') and prompt.endswith('"')) or (
                prompt.startswith("'") and prompt.endswith("'")
            ):
                prompt = prompt[1:-1]
        elif arg.startswith("SEC="):
            sec_raw = arg.split("=", 1)[1]
        elif arg.startswith("CAMERAS="):
            cameras_raw = arg.split("=", 1)[1]
        elif arg.startswith("EXTERIOR="):
            exterior_raw = arg.split("=", 1)[1]
        elif arg.startswith("ACTION="):
            action_raw = arg.split("=", 1)[1]
        elif arg.startswith("ZOOM="):
            zoom_raw = arg.split("=", 1)[1]
        elif arg.startswith("TIMEOUT="):
            timeout_raw = arg.split("=", 1)[1]
        elif arg.startswith("LOG="):
            raw = arg.split("=", 1)[1].strip().strip("\"'").lower()
            if raw == "outcome":
                log_outcome = True
            elif raw not in ("", "0", "false", "no", "off", "none"):
                raise SystemExit(
                    f"LOG must be 'outcome' or off, got {arg!r}")
        elif arg.startswith("PATH="):
            raw = arg.split("=", 1)[1].strip().strip("\"'")
            # Empty PATH= means default data_study/cond… layout.
            path_name = raw if raw else None
        elif arg.startswith("DISC="):
            raw = arg.split("=", 1)[1].strip().strip("\"'").lower()
            if raw in ("1", "true", "yes", "on"):
                disc_override = True
            elif raw in ("0", "false", "no", "off"):
                disc_override = False
            else:
                raise SystemExit(
                    f"DISC must be 0 or 1, got {arg!r}")
        elif arg.startswith("CKPT="):
            ckpt_raw = arg.split("=", 1)[1].strip().strip("\"'")
        else:
            overrides.append(arg)
    if mode is None:
        raise SystemExit(
            "MODE=sec_base|1|2|3|policy is required, e.g.\n"
            '  uv run python pi_study.py MODE=policy PROMPT="pick up the cup"'
        )
    if prompt is None and mode != "sec_base":
        raise SystemExit(
            'PROMPT="..." is required for this mode, e.g.\n'
            '  uv run python pi_study.py MODE=policy PROMPT="pick up the cup"'
        )
    if prompt is None:
        prompt = ""

    # SEC=0 disables Stroop for robot modes; sec_base always keeps it on.
    if sec_raw is not None:
        text = str(sec_raw).strip().strip("\"'").lower()
        if text in ("0", "false", "no", "off"):
            if mode == "sec_base":
                raise SystemExit(
                    "SEC=0 is not allowed with MODE=sec_base (that mode is Stroop-only)."
                )
            os.environ["SEC"] = "0"
        elif text in ("1", "true", "yes", "on", ""):
            os.environ["SEC"] = "1"
        else:
            raise SystemExit(f"SEC must be 0 or 1, got SEC={sec_raw!r}")
    elif mode == "sec_base":
        os.environ["SEC"] = "1"
    else:
        os.environ.setdefault("SEC", "1")
        if os.environ.get("SEC", "1").strip().lower() in ("0", "false", "no", "off"):
            if mode == "sec_base":
                raise SystemExit(
                    "SEC=0 is not allowed with MODE=sec_base (that mode is Stroop-only)."
                )

    if cameras_raw is not None:
        text = str(cameras_raw).strip().strip("\"'").lower()
        if text in ("0", "false", "no", "off"):
            os.environ["CAMERAS"] = "0"
        elif text in ("1", "true", "yes", "on", ""):
            os.environ["CAMERAS"] = "1"
        else:
            raise SystemExit(f"CAMERAS must be 0 or 1, got CAMERAS={cameras_raw!r}")
    else:
        os.environ.setdefault("CAMERAS", "1")
        if os.environ.get("CAMERAS", "1").strip().lower() in (
            "0", "false", "no", "off",
        ):
            os.environ["CAMERAS"] = "0"

    if exterior_raw is not None:
        text = str(exterior_raw).strip().strip("\"'").lower()
        if text in ("", "zed", "third_person", "default"):
            os.environ["EXTERIOR"] = "zed"
        elif text in ("d415", "realsense", "realsense_d415"):
            if mode != "policy":
                raise SystemExit("EXTERIOR=d415 only applies to MODE=policy")
            os.environ["EXTERIOR"] = "d415"
        else:
            raise SystemExit(f"EXTERIOR must be zed or d415, got EXTERIOR={exterior_raw!r}")
    else:
        os.environ.setdefault("EXTERIOR", "zed")

    if zoom_raw is not None:
        zoom = _parse_zoom(zoom_raw)
    else:
        existing_zoom = os.environ.get("ZOOM")
        zoom = 1.0 if existing_zoom is None or not str(existing_zoom).strip() else _parse_zoom(existing_zoom)
    os.environ["ZOOM"] = f"{zoom:g}"
    if action_raw is not None:
        action = str(action_raw).strip().strip("\"'").lower()
    else:
        action = os.environ.get("ACTION", "jointvel").strip().strip("\"'").lower() or "jointvel"
    if action in ("jointpos", "joint_pos", "jointpose", "pos", "position"):
        os.environ["ACTION"] = "jointpos"
        print(
            "  [action] ACTION=jointpos — commanding absolute joint targets "
            "from pi05_droid_jointpos.",
            flush=True,
        )
    elif action in ("jointvel", "joint_vel", "vel", "velocity", ""):
        os.environ["ACTION"] = "jointvel"
    else:
        raise SystemExit(
            f"ACTION must be jointvel or jointpos, got ACTION={action!r}"
        )
    # MODE=3's live discriminator was fit on the joint-velocity model's hidden
    # states, so its scores mean nothing for a joint-position model.
    if os.environ["ACTION"] == "jointpos" and mode == 3:
        raise SystemExit(
            "ACTION=jointpos is supported with MODE=2 and MODE=policy, not "
            "MODE=3: the discriminator was trained on the joint-velocity model.")
    if zoom > 1:
        print(
            f"  [zoom] ZOOM={zoom:g} center-crops the third-person image sent "
            "to the policy. Camera videos stay full resolution; "
            "policy_exterior.mp4 is the exact model input.",
            flush=True,
        )

    if timeout_raw is not None:
        seconds = _parse_timeout_seconds(timeout_raw)
        if mode != "policy":
            print(
                f"  [timeout] TIMEOUT={seconds:g} ignored (only applies to MODE=policy)",
                flush=True,
            )
        else:
            os.environ["TIMEOUT"] = f"{seconds:g}"
    elif mode == "policy":
        existing = os.environ.get("TIMEOUT")
        if existing is None or not str(existing).strip():
            os.environ["TIMEOUT"] = "30"
        else:
            os.environ["TIMEOUT"] = f"{_parse_timeout_seconds(existing):g}"

    # None = pretrained; int = fixed fine-tune; "all" = blind balanced mix.
    ckpt_id: int | str | None = None
    if ckpt_raw is not None and ckpt_raw != "":
        raw_l = ckpt_raw.lower()
        if ckpt_raw in ("1", "2", "3"):
            ckpt_id = int(ckpt_raw)
        elif raw_l == "all":
            ckpt_id = "all"
        else:
            print(
                f"  [ckpt] CKPT={ckpt_raw!r} is not 1|2|3|all — using pretrained "
                "pi05_droid",
                flush=True,
            )
    if ckpt_id is not None and mode != "policy":
        print(
            f"  [ckpt] CKPT={ckpt_id} ignored (only applies to MODE=policy)",
            flush=True,
        )
        ckpt_id = None

    return mode, prompt, overrides, log_outcome, path_name, disc_override, ckpt_id


def _parse_zoom(raw: str) -> float:
    """Parse ZOOM= as a magnification of at least 1 (1 = full frame)."""
    text = str(raw).strip().strip("\"'")
    try:
        zoom = float(text)
    except ValueError:
        raise SystemExit(
            f"ZOOM must be a number of at least 1, got ZOOM={raw!r}"
        ) from None
    if not (zoom >= 1) or zoom != zoom:
        raise SystemExit(f"ZOOM must be >= 1, got ZOOM={raw!r}")
    return zoom


def _exterior_zoom() -> float:
    return _parse_zoom(os.environ.get("ZOOM", "1"))


def _parse_timeout_seconds(raw: str) -> float:
    """Parse TIMEOUT= as a positive number of seconds."""
    text = str(raw).strip().strip("\"'")
    try:
        seconds = float(text)
    except ValueError:
        raise SystemExit(
            f"TIMEOUT must be a number of seconds, got TIMEOUT={raw!r}"
        ) from None
    if not (seconds > 0) or seconds != seconds:
        raise SystemExit(f"TIMEOUT must be > 0, got TIMEOUT={raw!r}")
    return seconds


def _policy_episode_timeout_s() -> float:
    """Ctrl-C deadline for MODE=policy. Default 30s; override with TIMEOUT=."""
    return _parse_timeout_seconds(os.environ.get("TIMEOUT", "30"))


def _sec_armed() -> bool:
    """True when SEC=1 (Stroop secondary task armed; study default)."""
    return os.environ.get("SEC", "1").strip().lower() not in (
        "0", "false", "no", "off",
    )


def _stop_stroop_session(bridge) -> None:
    """Turn Stroop OFF on the wire (ep_stop / wait / SEC=0)."""
    if bridge is None:
        return
    stop = getattr(bridge, "set_stroop_session", None)
    if callable(stop):
        try:
            stop(False, force=True)
        except TypeError:
            stop(False)


def _start_stroop_now(bridge) -> None:
    """Turn Stroop ON with first question now (ep_start, SEC=1).

    Always pulse OFF→ON so each ep_start is a rising edge on Quest
    (``ar_stroop_session`` + ``stroop_first_now``), even if a prior stop was
    missed. Do not relaunch apps mid-run.
    """
    if bridge is None or not _sec_armed():
        return
    stop = getattr(bridge, "set_stroop_session", None)
    start = stop  # same method; ON/OFF via arg
    if callable(stop):
        try:
            stop(False, force=True)
        except TypeError:
            stop(False)
        time.sleep(0.05)
        try:
            stop(True)
        except TypeError:
            stop(True)
        return
    force = getattr(bridge, "force_stroop_on_wire", None)
    if callable(force):
        force()


def make_study_teleop_operator(cfg, bridge=None, *, study_mode=None):
    """Study operator on ARAttempt only (no Teleop APK / no mid-run app switches).

    Clutch axes use the same teleop_dev room-fixed bake via ``configure_room_fixed``.
    Stick L/R → j7 follows ``teleop.oculus.wrist_roll_sign`` (CW/CCW).
    """
    from clear_franka.operator_input import VrTakeoverOperatorInput

    oc = cfg.teleop.oculus
    reset_s = RESET_LONG_PRESS_S
    stop_s = float(oc.get("stop_hold_s", reset_s))

    if bridge is None:
        return make_operator_input(
            cfg, reset_long_press_s=reset_s, room_fixed_axes=True,
        )

    ar_net = getattr(bridge, "oculus_controller", lambda: None)()
    if ar_net is None:
        return make_operator_input(
            cfg, reset_long_press_s=reset_s, room_fixed_axes=True,
        )

    if hasattr(ar_net, "configure_room_fixed"):
        ar_net.configure_room_fixed(dict(oc))
    if hasattr(ar_net, "configure_direct_filter"):
        ar_net.configure_direct_filter(dict(oc))
    if hasattr(ar_net, "configure_wrist_joystick"):
        ar_net.configure_wrist_joystick(dict(oc))
        # Match teleop_dev stick CW/CCW (config wrist_roll_sign, default -1).
        if hasattr(ar_net, "wrist_roll_sign"):
            ar_net.wrist_roll_sign = float(oc.get("wrist_roll_sign", -1.0))
    try:
        from ar_network_controller import NetworkOculusAsMouseDevice
    except ImportError:
        from ar_viz.ar_network_controller import NetworkOculusAsMouseDevice  # type: ignore

    device = NetworkOculusAsMouseDevice(
        ar_net,
        pos_offset_gain=float(oc.get("pos_offset_gain", 3.0)),
        rot_offset_gain=float(oc.get("rot_offset_gain", 1.0)),
    )
    device.motion_mode = str(oc.get("motion_mode", "joint_position_orientation"))
    operator = VrTakeoverOperatorInput(
        device,
        name="ARAttempt teleop (teleop_dev axes)",
        reset_long_press_s=reset_s,
        stop_hold_s=stop_s,
        reset_chord_enabled=False,
    )
    # print(
    #     "  Operator: ARAttempt only — stays in-app (no Teleop APK switches). "
    #     "Axes = teleop_dev bake; stick L/R = j7 CW/CCW (same as MODE=4).",
    #     flush=True,
    # )
    return operator


# True only while a study episode is actively running (not sec_base).
_EPISODE_RUNNING = False


def episode_is_running() -> bool:
    """True between ep_start and ep_stop (tape / teleop / disc-stop)."""
    return bool(_EPISODE_RUNNING)


def begin_episode_running(
    bridge,
    episode_path: Path | str | None,
    *,
    study_mode,
    episode_index: int,
    prompt: str = "",
) -> None:
    """ep_start: mark episode active and start Stroop (SEC=1).

    Stroop canvas ON + first trial now; OFF again only at ``end_episode_running``.
    """
    global _EPISODE_RUNNING
    if str(study_mode) == "sec_base":
        return
    _EPISODE_RUNNING = True
    if bridge is not None and hasattr(bridge, "set_episode_running"):
        bridge.set_episode_running(True)
    # print(
    #     f"  [ep_start] episode {episode_index} mode={study_mode}"
    #     + (" — Stroop ON" if _sec_armed() else " — Stroop off (SEC=0)"),
    #     flush=True,
    # )
    _start_stroop_episode(
        bridge,
        episode_path,
        study_mode=study_mode,
        episode_index=episode_index,
        prompt=prompt,
    )


def end_episode_running(
    bridge,
    episode_path: Path | str | None = None,
    *,
    study_mode=None,
    episode_index: int | None = None,
    prompt: str | None = None,
    stop_reason: str | None = None,
) -> None:
    """ep_stop: write sec_test and turn Stroop OFF until the next ep_start."""
    global _EPISODE_RUNNING
    if str(study_mode) == "sec_base":
        return
    was = bool(_EPISODE_RUNNING)
    _EPISODE_RUNNING = False
    if bridge is not None and hasattr(bridge, "set_episode_running"):
        bridge.set_episode_running(False)
    # print(
    #     "  [ep_stop] — Stroop OFF until next short-press B",
    #     flush=True,
    # )
    if was:
        _finalize_stroop_episode(
            bridge,
            episode_path,
            study_mode=study_mode,
            episode_index=episode_index,
            prompt=prompt,
            stop_reason=stop_reason,
        )
    else:
        # Still force OFF so a stuck canvas cannot linger between episodes.
        _stop_stroop_session(bridge)


def _show_stroop_canvas(bridge) -> None:
    """Show Stroop canvas (ep_start)."""
    _start_stroop_now(bridge)


def _joints_near_home(robot, reset_joint_config, *, tol_rad: float = 0.08) -> bool:
    """True when measured joints are close to the study home pose."""
    try:
        from record_replay_path import _measured_q
    except Exception:
        _measured_q = None
    q = None
    if callable(_measured_q):
        with contextlib.suppress(Exception):
            q = _measured_q(robot)
    if q is None:
        with contextlib.suppress(Exception):
            state = robot.state_d
            q = np.asarray(getattr(state, "q", None), dtype=float).reshape(-1)
    if q is None or len(q) < 7:
        return False
    home = np.asarray(reset_joint_config, dtype=float).reshape(-1)[:7]
    return bool(np.max(np.abs(q[:7] - home)) <= float(tol_rad))


def _drop_deferred_b(operator) -> None:
    """Clear a leftover short-B deferral on the operator (and a wrapped base)."""
    for obj in (operator, getattr(operator, "_base", None) if operator is not None else None):
        if obj is None:
            continue
        if hasattr(obj, "_deferred_authority"):
            obj._deferred_authority = False
        if hasattr(obj, "_undo_b_arm_t"):
            obj._undo_b_arm_t = None


def _clear_stale_b_edges(operator) -> None:
    """Consume leftover B hold/release/deferral so it cannot start an episode.

    ep_stop is long-B; homing then runs without polling. The release (or a tap
    during homing) would otherwise land as ``_deferred_authority`` on the first
    wait tick and look like a fresh short-press.
    """
    if operator is None:
        return
    idle_none = 0
    while True:
        command = None
        with contextlib.suppress(Exception):
            command = operator.poll()
        _drop_deferred_b(operator)
        if command is None:
            idle_none += 1
            held = bool(getattr(operator, "_b_held_prev", False))
            if not held or idle_none >= 15:
                _drop_deferred_b(operator)
                return
            time.sleep(0.02)
            continue
        idle_none = 0
        held = bool(getattr(command, "control_button_held", False))
        if not held:
            _drop_deferred_b(operator)
            return
        time.sleep(0.02)


def _short_b_ep_start_edge(operator, command) -> bool:
    """True when a short B completed (ep_start).

    ``VrTakeoverOperatorInput`` defers ``authority_toggled`` for the undo
    double-tap window. At home there is nothing to undo, and if the Quest
    sample stream goes stale the deferred edge never matures. Treat a just-
    armed deferral (short-B release) as the start edge immediately.
    """
    if command is not None and bool(getattr(command, "authority_toggled", False)):
        return True
    if operator is None:
        return False
    if bool(getattr(operator, "_deferred_authority", False)):
        operator._deferred_authority = False
        operator._undo_b_arm_t = None
        return True
    base = getattr(operator, "_base", None)
    if base is not None and bool(getattr(base, "_deferred_authority", False)):
        base._deferred_authority = False
        base._undo_b_arm_t = None
        return True
    return False


def _wait_for_ep_start_b(
    operator,
    bridge,
    robot,
    reset_joint_config,
    episode_index: int,
    terminal_m=None,
) -> None:
    """Idle at home until a *new* short-press B (ep_start).

    Leftover B from ep_stop / homing is swallowed first. Start requires B to
    go down during this wait, then a short release. Long B does not start.
    """
    if bridge is not None:
        bridge.set_authority("idle")
        with contextlib.suppress(Exception):
            bridge.set_attention_cue(False)
            bridge.set_intervention_active(False)
            set_red = getattr(bridge, "set_red_frame", None)
            if callable(set_red):
                set_red(False)
        if hasattr(bridge, "set_episode_running"):
            bridge.set_episode_running(False)
        _stop_stroop_session(bridge)
        bridge.set_status_note("type t or short-press B to start")
    print(
        f"  At home — type t or short B starts episode {episode_index}. "
        "Enter stops a recording.",
        flush=True,
    )
    if terminal_m is not None:
        # Drop leftover keys from the previous episode so a t during playback
        # cannot immediately start the next recording. Enter only stops.
        getattr(terminal_m, "take_t", lambda: False)()
        getattr(terminal_m, "take_f", lambda: False)()
        getattr(terminal_m, "take_enter", lambda: False)()
        getattr(terminal_m, "take", lambda: False)()
    _clear_stale_b_edges(operator)
    saw_press_down = False
    last_hint_t = time.monotonic()
    while True:
        if not _joints_near_home(robot, reset_joint_config):
            if bridge is not None:
                bridge.set_status_note("homing…")
            print("  Arm left home — re-homing before ep_start.", flush=True)
            _home_policy_reset(robot, reset_joint_config)
            if bridge is not None:
                bridge.set_status_note("type t or short-press B to start")
            _clear_stale_b_edges(operator)
            saw_press_down = False
            time.sleep(0.05)
            continue
        # Enter while idle does not start an episode; it only stops one.
        if terminal_m is not None and getattr(
            terminal_m, "take_enter", lambda: False
        )():
            print(
                "  Enter only stops an episode that is recording. Type t to start.",
                flush=True,
            )
            continue
        # Terminal t (or f/m) while waiting = same as short B (not long-B start).
        if terminal_m is not None and (
            getattr(terminal_m, "take_t", lambda: False)()
            or getattr(terminal_m, "take_f", lambda: False)()
            or getattr(terminal_m, "take", lambda: False)()
        ):
            print(f"  Terminal — ep_start episode {episode_index}.", flush=True)
            return
        command = operator.poll() if operator is not None else None
        if command is not None:
            held = bool(getattr(command, "control_button_held", False))
            if held:
                saw_press_down = True
            # Long B while waiting is ignored (ep_stop only). That press
            # cannot also count as the next episode's short-B start.
            if bool(getattr(command, "toggle_recording", False)):
                saw_press_down = False
                _drop_deferred_b(operator)
        if saw_press_down and _short_b_ep_start_edge(operator, command):
            buzz = getattr(operator, "pulse_haptic", None)
            if callable(buzz):
                with contextlib.suppress(Exception):
                    buzz()
            return
        now = time.monotonic()
        if now - last_hint_t >= 8.0:
            last_hint_t = now
        time.sleep(0.02)


# Back-compat alias for older imports.
_wait_for_ep_start_a = _wait_for_ep_start_b


def _open_stroop_epoch_log(
    bridge,
    episode_path: Path | str | None,
    *,
    study_mode,
    episode_index: int,
    prompt: str = "",
) -> None:
    """Start the per-episode sec_test log while the canvas is already visible."""
    if bridge is None or not _sec_armed():
        return
    if hasattr(bridge, "mark_stroop_epoch"):
        bridge.mark_stroop_epoch()
    _begin_sec_test_log(
        bridge,
        episode_path,
        study_mode=study_mode,
        episode_index=episode_index,
        prompt=prompt,
    )


def _start_stroop_episode(
    bridge,
    episode_path: Path | str | None,
    *,
    study_mode,
    episode_index: int,
    prompt: str = "",
) -> None:
    """Arm Stroop at ep_start (SEC=1). Off at ep_stop until the next start."""
    if bridge is None:
        return
    if str(study_mode) == "sec_base":
        return
    if not _sec_armed():
        print("  [stroop] SEC=0 — canvas stays off.", flush=True)
        return
    # print(f"  [stroop] ON for episode {episode_index}", flush=True)
    _show_stroop_canvas(bridge)
    _open_stroop_epoch_log(
        bridge,
        episode_path,
        study_mode=study_mode,
        episode_index=episode_index,
        prompt=prompt,
    )


def _stroop_episode_metadata(bridge) -> dict:
    """Answered-trial count + per-trial log for episode metadata."""
    if bridge is None or not _sec_armed():
        return {}
    trials = bridge.stroop_trials() if hasattr(bridge, "stroop_trials") else []
    answered = (
        bridge.stroop_answered_count()
        if hasattr(bridge, "stroop_answered_count")
        else sum(1 for t in trials if "answered_s" in t or "x_pressed_s" in t)
    )
    return {"stroop_trials": trials, "stroop_answered": int(answered)}


def _finalize_stroop_episode(
    bridge,
    episode_path: Path | str | None,
    *,
    study_mode=None,
    episode_index: int | None = None,
    prompt: str | None = None,
    stop_reason: str | None = None,
) -> None:
    """Write sec_test_result and turn Stroop OFF (ep_stop)."""
    _write_sec_test_result(
        bridge,
        episode_path,
        study_mode=study_mode,
        episode_index=episode_index,
        prompt=prompt,
        stop_reason=stop_reason,
    )
    _stop_stroop_session(bridge)


def _begin_sec_test_log(
    bridge,
    episode_path: Path | str | None,
    *,
    study_mode,
    episode_index: int,
    prompt: str = "",
) -> None:
    """Start a live ``sec_test_result.json`` for this episode (SEC=1 only)."""
    if bridge is None or not _sec_armed() or episode_path is None:
        return
    start = getattr(bridge, "set_sec_test_log_path", None)
    if not callable(start):
        return
    path = Path(episode_path) / "sec_test_result.json"
    start(
        path,
        meta={
            "study_mode": study_mode,
            "study_episode": int(episode_index),
            "prompt": str(prompt or ""),
            "script": "pi_study.py",
        },
    )


def _write_sec_test_result(
    bridge,
    episode_path: Path | str | None,
    *,
    study_mode=None,
    episode_index: int | None = None,
    prompt: str | None = None,
    stop_reason: str | None = None,
) -> None:
    """Finalize ``sec_test_result.json`` with exact shown/X wall times."""
    if bridge is None or not _sec_armed() or episode_path is None:
        return
    write = getattr(bridge, "write_sec_test_result", None)
    if not callable(write):
        return
    meta = {
        "study_mode": study_mode,
        "study_episode": episode_index,
        "prompt": prompt,
        "stop_reason": stop_reason,
        "script": "pi_study.py",
        "ended_unix": round(time.time(), 6),
    }
    write(Path(episode_path), **meta)
    clear = getattr(bridge, "clear_sec_test_log_path", None)
    if callable(clear):
        clear()


class TerminalMWatcher:
    """Watch stdin for typed ``m`` / ``f`` / ``t`` / Enter (study episode + MODE=3).

    ``m`` — MODE=3 intervene (and MODE=policy episode start/end, legacy).
    ``f`` — same effect as long-press B (start/end episode / Stroop block).
    ``t`` — same as short-press B while waiting at home (ep_start).
    Enter — stop the episode that is recording (save, home, wait for ``t``).
            It does not start an episode and it does not exit.

    Uses cbreak when stdin is a TTY so ``m``/``f``/``t`` do not need Enter.
    Falls back to line-buffered reads otherwise. Ctrl-C is left to the main thread.
    """

    def __init__(self):
        self._m_flag = threading.Event()
        self._f_flag = threading.Event()
        self._t_flag = threading.Event()
        self._enter_flag = threading.Event()
        self._stop = threading.Event()
        self._paused = False
        self._idle = threading.Event()
        self._idle.set()
        self._fd = None
        self._old_attrs = None
        self._thread = threading.Thread(
            target=self._run, name="terminal-mf", daemon=True)

    def start(self) -> None:
        if not self._thread.is_alive():
            self._thread.start()

    def close(self) -> None:
        self._stop.set()

    def pause(self) -> None:
        """Ignore keys and restore cooked stdin for an outcome prompt.

        The watcher keeps the tty in cbreak (no echo) so ``m``/``f``/``t``
        don't need Enter. ``input()`` cannot show or accept ``0`` in that
        mode, so wait until the reader is idle and put the tty back.
        """
        self._paused = True
        self._m_flag.clear()
        self._f_flag.clear()
        self._t_flag.clear()
        self._enter_flag.clear()
        deadline = time.monotonic() + 0.5
        while time.monotonic() < deadline and not self._idle.is_set():
            time.sleep(0.02)
        self._restore_tty()

    def _restore_tty(self) -> None:
        fd = self._fd
        old = self._old_attrs
        if fd is None or old is None:
            return
        with contextlib.suppress(Exception):
            termios.tcsetattr(fd, termios.TCSANOW, old)
            self._force_cooked(fd)

    def _force_cooked(self, fd) -> None:
        """Line mode where Enter (CR) ends the line.

        The saved shell settings on this tty have ``-icrnl``, so restoring
        them leaves Enter as a literal ``^M`` and ``input()`` never returns.
        """
        mode = termios.tcgetattr(fd)
        mode[tty.IFLAG] |= termios.ICRNL
        mode[tty.LFLAG] |= (
            termios.ICANON | termios.ECHO | termios.ECHOE | termios.ISIG
        )
        mode[tty.CC][termios.VEOL] = b"\r"[0]
        termios.tcsetattr(fd, termios.TCSANOW, mode)

    def resume(self) -> None:
        self._paused = False
        fd = self._fd
        if fd is None:
            return
        with contextlib.suppress(Exception):
            tty.setcbreak(fd)

    def take(self) -> bool:
        """Consume a typed ``m`` (intervene / policy episode)."""
        return self._take(self._m_flag)

    def take_f(self) -> bool:
        """Consume a typed ``f`` (same as long-press B)."""
        return self._take(self._f_flag)

    def take_t(self) -> bool:
        """Consume a typed ``t`` (same as short-press B at home / ep_start)."""
        return self._take(self._t_flag)

    def take_enter(self) -> bool:
        """Consume Enter (stop the recording; do not exit the session)."""
        return self._take(self._enter_flag)

    def _take(self, flag: threading.Event) -> bool:
        if self._paused:
            return False
        if not flag.is_set():
            return False
        flag.clear()
        return True

    def _note_chars(self, text: str) -> None:
        # Cbreak delivers Enter as one character. A line-buffered empty line
        # (just the newline) is the same key. Don't treat the newline on "t\n"
        # as Enter, or starting an episode would also stop it.
        if text in ("\r", "\n") or (text.strip() == "" and text != ""):
            self._enter_flag.set()
            return
        lower = text.lower()
        if "m" in lower:
            self._m_flag.set()
        if "f" in lower:
            self._f_flag.set()
        if "t" in lower:
            self._t_flag.set()

    def _run(self) -> None:
        if not sys.stdin.isatty():
            while not self._stop.is_set():
                if self._paused:
                    time.sleep(0.05)
                    continue
                try:
                    line = sys.stdin.readline()
                except Exception:
                    return
                if not line:
                    time.sleep(0.05)
                    continue
                self._note_chars(line)
            return
        fd = sys.stdin.fileno()
        try:
            old = termios.tcgetattr(fd)
        except termios.error:
            return
        self._fd = fd
        self._old_attrs = old
        try:
            tty.setcbreak(fd)
            while not self._stop.is_set():
                if self._paused:
                    self._idle.set()
                    time.sleep(0.05)
                    continue
                self._idle.clear()
                ready, _, _ = select.select([sys.stdin], [], [], 0.1)
                if not ready or self._paused:
                    continue
                ch = sys.stdin.read(1)
                if ch:
                    self._note_chars(ch)
        except Exception:
            pass
        finally:
            self._idle.set()
            self._restore_tty()


def _policy_neutral_command() -> OperatorCommand:
    """One policy-tick with no operator input (keeps ``_run_episode`` stepping)."""
    return OperatorCommand(
        translation=np.zeros(3, dtype=float),
        rotation=np.zeros(3, dtype=float),
        motion_enabled=False,
        motion_frame="base",
    )


@contextlib.contextmanager
def prevent_keyboard_interrupt():
    """Delay SIGINT until after the protected block.

    Ctrl-C while the client is blocked waiting on an action chunk raises inside
    the websocket read and kills the connection, so the rollout can't be stopped
    cleanly. Deferring the signal lets the call finish first.
    """
    interrupted = False
    original_handler = signal.getsignal(signal.SIGINT)

    def handler(signum, frame):
        nonlocal interrupted
        interrupted = True

    signal.signal(signal.SIGINT, handler)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, original_handler)
        if interrupted:
            raise KeyboardInterrupt


def delta_to_joint_action(delta, max_joint_delta: float) -> np.ndarray:
    """Inverse of joint_action_to_delta: radians -> normalized policy action.

    Teleoperated steps are recorded in the SAME space the policy emits, so a
    fine-tune sees one action definition regardless of who produced the step.
    Without this the human episodes would be in radians and the policy ones
    normalized, and nothing downstream would flag the mismatch.
    """
    if max_joint_delta <= 0:
        return np.zeros(7, dtype=float)
    return np.clip(np.asarray(delta, dtype=float) / max_joint_delta, -1.0, 1.0)


def joint_action_to_delta(action, max_joint_delta: float) -> np.ndarray:
    """Convert a normalized 7-dim joint action to a position delta in radians.

    Mirrors `droid.franka.robot._joint_velocity_to_delta`. Despite the name the
    policy's "joint velocity" is consumed as a per-step position delta. The
    uniform rescale preserves the action's direction; it is a no-op after the
    clip, and is kept so the mapping stays faithful if the clip is relaxed.
    """
    a = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
    max_norm = np.abs(a).max()
    if max_norm > 1.0:
        a = a / max_norm
    return a * max_joint_delta


def absolute_joint_target(action, joint_pos, max_joint_delta: float,
                          lower, upper) -> tuple[np.ndarray, bool]:
    """Joint-position policy row -> (target to command, whether it was capped).

    The row is an absolute joint target. A step is held to the velocity path's
    reach -- max_joint_delta on the largest joint, direction kept -- so a target
    far from the arm (an off-distribution prediction) cannot jump it there in
    one tick.
    """
    joint_pos = np.asarray(joint_pos, dtype=float)[:7]
    target = np.clip(np.asarray(action, dtype=float)[:7], lower, upper)
    delta = target - joint_pos
    peak = float(np.abs(delta).max())
    if max_joint_delta > 0 and peak > max_joint_delta:
        capped = joint_pos + delta * (max_joint_delta / peak)
        return np.clip(capped, lower, upper), True
    return target, False


def policy_action_space_mismatch(chunk, joint_pos, absolute: bool) -> str | None:
    """Why `chunk` does not look like the action space ACTION= promised, or None.

    The policy server reports nothing about its model, so the first row is the
    only evidence. An absolute target sits next to the arm's joints; a
    normalized velocity is a small number in about [-1, 1] and cannot reproduce
    joints 4 and 6, which sit near -2.1 and 2.1 rad at home.
    """
    row = np.asarray(chunk, dtype=float)[0, :7]
    q = np.asarray(joint_pos, dtype=float)[:7]
    distance = float(np.abs(row - q).max())
    if absolute and distance > 0.6:
        return (
            f"ACTION=jointpos, but the policy's first target is {distance:.2f} rad "
            "from the arm's joints, so the server is not serving a joint-position "
            "model. Serve a joint-position checkpoint, or drop ACTION=jointpos.")
    if not absolute and distance < 0.3 and float(np.abs(row).max()) > 1.5:
        return (
            "The policy returned absolute joint angles, but ACTION=jointvel, so "
            "the server is serving a joint-position model. Add ACTION=jointpos, "
            "or serve the joint-velocity checkpoint.")
    return None


# --- AR ghost/execution diagnostics ---------------------------------------
# Silent unless AR_DIAG=1. The ghost is integrated open loop from one anchor,
# while the arm is commanded from freshly measured joints every tick, so any
# motion the arm fails to cover inside a tick is dropped instead of carried
# forward. These prints expose that gap directly.
_AR_DIAG = os.environ.get("AR_DIAG", "0").strip() not in ("", "0", "false", "False")
_AR_DIAG_STATE: dict = {}


def _ar_fmt(v) -> str:
    a = np.asarray(v, dtype=float).reshape(-1)[:7]
    return " ".join(f"{float(x):+7.3f}" for x in a)


def _ar_diag_ghost(ghost, joint_pos) -> None:
    """New chunk: the row AR draws, and how far the arm got toward the last one."""
    if not _AR_DIAG or ghost is None:
        return
    rows = np.asarray(ghost, dtype=float)
    if len(rows) == 0:
        return
    step = min(_AR_GHOST_ROW, len(rows) - 1)
    target = rows[step][:7].copy()
    q = np.asarray(joint_pos, dtype=float)[:7]
    prev = _AR_DIAG_STATE.get("ghost_target")
    print(f"\n[ardiag] === NEW CHUNK  rows={len(rows)}  drawn row={step} ===", flush=True)
    print(f"[ardiag]   anchor q (measured) = {_ar_fmt(q)}", flush=True)
    if _AR_DIAG_STATE.get("frac_calc") is not None:
        print(f"[ardiag]   damping share calc  = "
              f"{_ar_fmt(_AR_DIAG_STATE['frac_calc'])}", flush=True)
        print(f"[ardiag]   damping share used  = "
              f"{_ar_fmt(_AR_DIAG_STATE['frac'])}  ({_AR_GHOST_DAMP})", flush=True)
    print(f"[ardiag]   ghost[{step}] drawn      = {_ar_fmt(target)}", flush=True)
    if prev is not None:
        short = np.degrees(q - prev)
        print(f"[ardiag]   arm reached         = {_ar_fmt(q)}", flush=True)
        print(f"[ardiag]   SHORTFALL (deg)     = {_ar_fmt(short)}"
              f"   max={np.max(np.abs(short)):.2f}", flush=True)
    _AR_DIAG_STATE["ghost_target"] = target
    _AR_DIAG_STATE.pop("q_to", None)


def _ar_diag_step(idx, action, joint_pos, q_to, max_joint_delta,
                  joint_vel=None) -> None:
    """Per control tick: policy output, pi's conversion, and last tick's miss."""
    if not _AR_DIAG:
        return
    a = np.asarray(action, dtype=float)[:7]
    q = np.asarray(joint_pos, dtype=float)[:7]
    cmd = np.asarray(q_to, dtype=float)[:7]
    prev_cmd = _AR_DIAG_STATE.get("q_to")
    print(f"[ardiag]  step {idx}", flush=True)
    print(f"[ardiag]    policy action     = {_ar_fmt(a)}", flush=True)
    print(f"[ardiag]    delta rad (x{max_joint_delta:g}) = {_ar_fmt(a * max_joint_delta)}",
          flush=True)
    print(f"[ardiag]    measured q        = {_ar_fmt(q)}", flush=True)
    print(f"[ardiag]    commanded q_to    = {_ar_fmt(cmd)}", flush=True)
    if prev_cmd is not None:
        miss = np.degrees(q - prev_cmd)
        print(f"[ardiag]    untracked (deg)   = {_ar_fmt(miss)}"
              f"   max={np.max(np.abs(miss)):.2f}", flush=True)
    # Pair this tick's velocity with the deflection that has been driving it,
    # so the comparison must happen before the deflection is overwritten.
    _ar_diag_damper(joint_vel)
    _AR_DIAG_STATE["deflection"] = cmd - q
    _AR_DIAG_STATE["q_to"] = cmd.copy()


def _ar_diag_gains(stiffness, damping) -> None:
    """Remember the impedance gains, so the damper prediction can use them."""
    _AR_DIAG_STATE["K"] = np.asarray(stiffness, dtype=float)[:7]
    _AR_DIAG_STATE["D"] = np.asarray(damping, dtype=float)[:7]
    if _AR_DIAG:
        print(f"[ardiag] impedance K = {_ar_fmt(_AR_DIAG_STATE['K'])}", flush=True)
        print(f"[ardiag] impedance D = {_ar_fmt(_AR_DIAG_STATE['D'])}", flush=True)


def _ar_diag_damper(joint_vel) -> None:
    """Damper-limited or stuck? The two need opposite fixes.

    Damper-limited joints move, just slowly, at roughly K*e/D. Stuck joints hold
    a deflection at zero velocity because the spring torque never reaches
    breakaway friction. Measuring dq against the prediction tells them apart.
    """
    if joint_vel is None:
        return
    K = _AR_DIAG_STATE.get("K")
    D = _AR_DIAG_STATE.get("D")
    e = _AR_DIAG_STATE.get("deflection")
    if K is None or D is None or e is None:
        return

    dq = np.asarray(joint_vel, dtype=float)[:7]
    with np.errstate(divide="ignore", invalid="ignore"):
        pred = np.where(D > 0.0, K * e / D, np.nan)
    print(f"[ardiag]    dq measured       = {_ar_fmt(dq)}", flush=True)
    print(f"[ardiag]    dq if damper-lim  = {_ar_fmt(pred)}", flush=True)

    # Deflected but not moving is the signature of friction, not of damping.
    stuck = (np.abs(e) > 0.01) & (np.abs(dq) < 0.01)
    if np.any(stuck):
        names = " ".join(f"j{i + 1}" for i in np.nonzero(stuck)[0])
        print(f"[ardiag]    STUCK, deflected but still: {names}", flush=True)


# How the ghost accounts for the controller's damping.
_AR_GHOST_DAMP = os.environ.get("AR_GHOST_DAMP", "measured").strip().lower()
# Per tick now, so the horizon this averages over is ~1/w ticks, not chunks.
_AR_FRAC_W = float(os.environ.get("AR_FRAC_W", "0.05"))

# Rows of the chunk sent to the headset. 0 = all of them. Execution is capped
# separately by open_loop_horizon and is not affected by this.
_AR_GHOST_PUBLISH = int(os.environ.get("AR_GHOST_PUBLISH", "0"))
# AR_GHOSTS=0 disables policy/preview ghost projection on the headset (MODE=1
# already forces this off). Default on for MODE=2/3/policy.
_AR_GHOSTS_ENABLED = (os.environ.get("AR_GHOSTS") or "1").strip().lower() not in (
    "0", "false", "no", "off",
)
# The row the headset actually draws (GhostChunkVisualizer.singleGhostChunkStep).
# Diagnostics only -- it exists so the AR_DIAG log reports the row on screen
# rather than a different one.
_AR_GHOST_ROW = int(os.environ.get("AR_GHOST_ROW", "14"))

# Seconds to sleep when operator.poll() has nothing. Purely a GIL-yield: the
# loop has no work on this path, and without it the other threads in the process
# do not get scheduled. 0 restores the old spin.
_PI_IDLE_SLEEP = float(os.environ.get("PI_IDLE_SLEEP", "0.001"))
# Below this deflection a joint was not meaningfully asked to move (rad).
_AR_FRAC_MIN_DEFLECT = float(os.environ.get("AR_FRAC_MIN_DEFLECT", "0.01"))
# The fit may not fall below this multiple of the calculated share.
_AR_FRAC_FLOOR = float(os.environ.get("AR_FRAC_FLOOR", "0.5"))
_AR_FRAC_MIN_DELTA = float(os.environ.get("AR_FRAC_MIN_DELTA", "0.005"))


def _ar_calc_fraction(control_period):
    """Share of a commanded step the controller closes within one tick.

    pi sends a target with a zero reference velocity, so the damping term is
    D*qdot and the deflection decays as exp(-K t / D). Over one control period a
    joint therefore closes 1 - exp(-K*T/D) of whatever it was asked for.

    Inertia and friction are absent from that expression, so it is an upper
    bound; the measured correction carries what it leaves out.
    """
    K = _AR_DIAG_STATE.get("K")
    D = _AR_DIAG_STATE.get("D")
    if K is None or D is None:
        return None
    with np.errstate(divide="ignore", invalid="ignore"):
        safe_d = np.where(D > 0.0, D, np.inf)
        f = 1.0 - np.exp(-K * float(control_period) / safe_d)
    return np.clip(np.nan_to_num(f, nan=1.0), 0.0, 1.0)


def _ar_frac_update(joint_pos, q_to, driving=True) -> None:
    """Fit the delivered share from one tick's deflection.

    Fitting over a chunk looked like the honest horizon to measure, but the
    denominator there is a signed sum of deltas and it cancels: one real chunk
    asked j6 for -0.010 rad net while the arm travelled +0.102, giving a ratio of
    -10 that clipped to zero and taught the estimator that j6 delivers nothing.
    The deflection cannot cancel -- it is the instantaneous thing the joint is
    responding to -- so it is both the correct and the better-conditioned
    denominator, and it is available every tick instead of every eighth one.
    """
    if _AR_GHOST_DAMP != "measured":
        return
    if not driving or q_to is None:
        # Nothing to learn from a tick the policy did not drive, and the stored
        # deflection must go with it so the next fit cannot straddle a takeover.
        _AR_DIAG_STATE.pop("frac_q", None)
        _AR_DIAG_STATE.pop("frac_e", None)
        return

    q = np.asarray(joint_pos, dtype=float)[:7]
    prev_q = _AR_DIAG_STATE.get("frac_q")
    prev_e = _AR_DIAG_STATE.get("frac_e")
    frac = _AR_DIAG_STATE.get("frac")
    if prev_q is not None and prev_e is not None and frac is not None:
        # A joint barely asked to move measures encoder noise, not a share.
        use = np.abs(prev_e) >= _AR_FRAC_MIN_DEFLECT
        if np.any(use):
            inst = np.clip((q - prev_q)[use] / prev_e[use], 0.0, 1.0)
            frac[use] = (1.0 - _AR_FRAC_W) * frac[use] + _AR_FRAC_W * inst
            # A joint commanded a real delta that delivers none is a dead joint,
            # not a damped one. Holding the fit above a share of the physics
            # prediction keeps one bad stretch from being unrecoverable.
            calc = _AR_DIAG_STATE.get("frac_calc")
            if calc is not None:
                frac = np.maximum(frac, _AR_FRAC_FLOOR * calc)
            _AR_DIAG_STATE["frac"] = frac

    _AR_DIAG_STATE["frac_q"] = q.copy()
    _AR_DIAG_STATE["frac_e"] = np.asarray(q_to, dtype=float)[:7] - q


def _ar_damped_ghost(chunk, joint_pos, to_delta, max_joint_delta, lower, upper,
                     control_period):
    """Integrate the chunk the way the arm follows it, not the way it is asked.

    Identical to chunk_to_ghost except each delta is scaled by the share the
    controller delivers. With AR_GHOST_DAMP=off the scale is 1 and this returns
    chunk_to_ghost exactly.
    """
    if _AR_DIAG_STATE.get("frac") is None:
        calc = _ar_calc_fraction(control_period)
        if calc is None:
            calc = np.ones(7, dtype=float)
        _AR_DIAG_STATE["frac"] = calc.copy()
        _AR_DIAG_STATE["frac_calc"] = calc.copy()

    f = np.ones(7) if _AR_GHOST_DAMP == "off" else _AR_DIAG_STATE["frac"]

    q = np.asarray(joint_pos, dtype=float).copy()
    total = np.zeros(7, dtype=float)
    rows = []
    for a in np.asarray(chunk, dtype=float):
        delta = to_delta(a[:7], max_joint_delta)
        total += delta
        q = np.clip(q + f * delta, lower, upper)
        # pi binarises the gripper at 0.5 before it reaches the hardware, so a
        # ghost drawn from the raw action smears a snap into a slow squeeze and
        # never reads as closed until the real hand is already closing. Same
        # threshold here, so the ghost shows the close a whole horizon early.
        grip = 1.0 if float(a[-1]) > 0.5 else 0.0
        rows.append(np.concatenate([q, [grip]]))
    _AR_DIAG_STATE["pending_sum"] = total
    return np.asarray(rows)


def _slew_second_order(
    prev_target: np.ndarray,
    desired: np.ndarray,
    prev_vel: np.ndarray,
    dt: float,
    *,
    max_vel: float,
    max_acc: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Speed + accel-limited approach toward desired (same law as teleop_dev.py)."""
    prev_target = np.asarray(prev_target, dtype=float).reshape(-1)
    desired = np.asarray(desired, dtype=float).reshape(-1)
    prev_vel = np.asarray(prev_vel, dtype=float).reshape(-1)
    tick = max(float(dt), 1e-4)
    if max_vel <= 0.0:
        return prev_target.copy(), np.zeros_like(prev_target)

    err = desired - prev_target
    dist = float(np.linalg.norm(err))
    if (
        max_acc > 0.0
        and dist <= 0.5 * float(max_acc) * tick * tick
        and float(np.linalg.norm(prev_vel)) <= float(max_acc) * tick
    ):
        return desired.copy(), np.zeros_like(prev_target)
    if dist <= 1e-12:
        v_des = np.zeros_like(prev_target)
    else:
        v_cap = float(max_vel)
        if max_acc > 0.0:
            a = float(max_acc)
            v_cap = min(
                v_cap,
                float((-a * tick + np.sqrt((a * tick) ** 2 + 8.0 * a * dist)) / 2.0),
            )
        v_des = err * (v_cap / dist)

    if max_acc > 0.0:
        dv = v_des - prev_vel
        dv_max = float(max_acc) * tick
        n = float(np.linalg.norm(dv))
        if n > dv_max > 0.0:
            dv = dv * (dv_max / n)
        v_new = prev_vel + dv
    else:
        v_new = v_des

    n = float(np.linalg.norm(v_new))
    if n > max_vel > 0.0:
        v_new = v_new * (max_vel / n)
    return prev_target + v_new * tick, v_new


def _fmt_vec3(v) -> str:
    a = np.asarray(v, dtype=float).reshape(3)
    return f"[{a[0]:+.4f}, {a[1]:+.4f}, {a[2]:+.4f}]"


def _fmt_rot_deg(R) -> str:
    from scipy.spatial.transform import Rotation as _R

    rv = _R.from_matrix(np.asarray(R, dtype=float).reshape(3, 3)).as_rotvec()
    return _fmt_vec3(np.rad2deg(rv))


def _study_clutch_log_path(save_root: Path) -> Path | None:
    if not _env_flag("STUDY_TELEOP_LOG", default=True):
        return None
    d = Path(save_root) / "clutch_logs"
    d.mkdir(parents=True, exist_ok=True)
    return d / "clutch_all.jsonl"


def _start_quest_recorder(save_root: Path):
    """Begin on-headset screenrecord for the whole study process.

    Segments land under ``quest_recording/``. Before the first episode that is
    ``save_root/quest_recording/``; once an episode directory exists, call
    ``set_dest(episode_dir / "quest_recording")``.
    """
    try:
        from ar_viz.quest_screen_recorder import QuestScreenRecorder
    except ImportError:
        try:
            from quest_screen_recorder import QuestScreenRecorder  # type: ignore
        except ImportError:
            print("  [quest-rec] module missing — skipping headset capture", flush=True)
            return None
    rec = QuestScreenRecorder(Path(save_root) / "quest_recording")
    rec.start()
    return rec


def _quest_rec_set_episode(quest_rec, episode_dir: Path | None) -> None:
    if quest_rec is None or episode_dir is None:
        return
    quest_rec.set_dest(Path(episode_dir) / "quest_recording")


def _study_log_clutch_end(
    *,
    clutch_log: dict,
    robot_pos: np.ndarray,
    robot_rot: np.ndarray,
    hand_dp: np.ndarray | None,
    hand_dR: np.ndarray | None,
    caps: dict,
    log_path: Path | None,
) -> None:
    """teleop_dev-style clutch summary for pi_study takeover diagnosis."""
    dp = (
        np.asarray(hand_dp, dtype=float).reshape(3)
        if hand_dp is not None
        else np.asarray(clutch_log.get("last_dp", np.zeros(3)), dtype=float).reshape(3)
    )
    dR = (
        np.asarray(hand_dR, dtype=float).reshape(3, 3)
        if hand_dR is not None
        else np.asarray(clutch_log.get("last_dR", np.eye(3)), dtype=float).reshape(3, 3)
    )
    ee_dp = np.asarray(robot_pos, dtype=float) - clutch_log["ee_pos0"]
    ee_dR = np.asarray(robot_rot, dtype=float) @ clutch_log["ee_rot0"].T
    from scipy.spatial.transform import Rotation as _R

    pos_err = float(np.linalg.norm(ee_dp - dp))
    rot_err = float(np.linalg.norm(_R.from_matrix(ee_dR @ dR.T).as_rotvec()))
    dur = time.monotonic() - clutch_log["t0"]
    total = max(int(clutch_log.get("total_ticks", 0)), 1)
    limited = int(clutch_log.get("limited_ticks", 0))
    max_lin = float(caps.get("max_linear_speed", 0.0))
    max_ang = float(caps.get("max_angular_speed", 0.0))
    peak_v = float(clutch_log.get("peak_hand_speed", 0.0))
    peak_w = float(clutch_log.get("peak_hand_ang", 0.0))
    pos_dir_align = ""
    dp_n = float(np.linalg.norm(dp))
    ee_dp_n = float(np.linalg.norm(ee_dp))
    if dp_n > 0.02 and ee_dp_n > 0.01:
        pos_dir_align = (
            f"  pos dir align     {float(np.dot(dp / dp_n, ee_dp / ee_dp_n)):+.2f}  "
            "(1=same direction)\n"
        )
    summary = (
        "[study-clutch] END\n"
        f"  duration          {dur:.2f} s\n"
        f"  peak hand speed   {peak_v:.3f} m/s (cap {max_lin:.2f}) "
        f"{'OVER LIMIT' if peak_v > max_lin + 1e-3 else 'within limit'}\n"
        f"  peak hand ang     {peak_w:.3f} rad/s (cap {max_ang:.2f}) "
        f"{'OVER LIMIT' if peak_w > max_ang + 1e-3 else 'within limit'}\n"
        f"  peak |hand Δpos|  {float(clutch_log.get('peak_dp_norm', 0.0)):.4f} m\n"
        f"  peak |hand Δrot|  {float(clutch_log.get('peak_dR_deg', 0.0)):.2f} deg\n"
        f"  rate-limited ticks {limited}/{total}\n"
        f"  rot-dominant ticks {int(clutch_log.get('rot_dom_ticks', 0))}/{total}\n"
        f"  fine_motion (last) {float(clutch_log.get('last_fine_scale', 1.0)):.2f}\n"
        f"  hand Δpos         {_fmt_vec3(dp)}  (robot base)\n"
        f"  EE Δpos           {_fmt_vec3(ee_dp)}\n"
        f"  |Δpos mismatch|   {pos_err:.4f} m\n"
        f"{pos_dir_align}"
        f"  |Δrot mismatch|   {np.degrees(rot_err):.2f} deg\n"
        f"  EE pos final      {_fmt_vec3(robot_pos)}"
    )
    # print(summary, flush=True)
    if log_path is not None:
        try:
            import json as _json

            with open(log_path, "a", encoding="utf-8") as fh:
                fh.write(_json.dumps({
                    "duration_s": dur,
                    "peak_hand_speed_m_s": peak_v,
                    "peak_hand_ang_rad_s": peak_w,
                    "peak_dp_norm_m": float(clutch_log.get("peak_dp_norm", 0.0)),
                    "peak_dR_deg": float(clutch_log.get("peak_dR_deg", 0.0)),
                    "limited_ticks": limited,
                    "total_ticks": total,
                    "rot_dom_ticks": int(clutch_log.get("rot_dom_ticks", 0)),
                    "last_fine_scale": float(clutch_log.get("last_fine_scale", 1.0)),
                    "pos_err_m": pos_err,
                    "rot_err_deg": float(np.degrees(rot_err)),
                    "hand_dp": [float(v) for v in dp],
                    "ee_dp": [float(v) for v in ee_dp],
                }) + "\n")
        except Exception:
            pass


def _fmt_vec3(v) -> str:
    a = np.asarray(v, dtype=float).reshape(3)
    return f"[{a[0]:+.4f}, {a[1]:+.4f}, {a[2]:+.4f}]"


def _fmt_rot_deg(R) -> str:
    from scipy.spatial.transform import Rotation as _R

    rv = _R.from_matrix(np.asarray(R, dtype=float).reshape(3, 3)).as_rotvec()
    return _fmt_vec3(np.rad2deg(rv))


def _study_clutch_log_path(save_root: Path) -> Path | None:
    if not _env_flag("STUDY_TELEOP_LOG", default=True):
        return None
    d = Path(save_root) / "clutch_logs"
    d.mkdir(parents=True, exist_ok=True)
    return d / "clutch_all.jsonl"


def _start_quest_recorder(save_root: Path):
    """Begin on-headset screenrecord for the whole study process.

    Segments land under ``quest_recording/``. Before the first episode that is
    ``save_root/quest_recording/``; once an episode directory exists, call
    ``set_dest(episode_dir / "quest_recording")``.
    """
    try:
        from ar_viz.quest_screen_recorder import QuestScreenRecorder
    except ImportError:
        try:
            from quest_screen_recorder import QuestScreenRecorder  # type: ignore
        except ImportError:
            print("  [quest-rec] module missing — skipping headset capture", flush=True)
            return None
    rec = QuestScreenRecorder(Path(save_root) / "quest_recording")
    rec.start()
    return rec


def _quest_rec_set_episode(quest_rec, episode_dir: Path | None) -> None:
    if quest_rec is None or episode_dir is None:
        return
    quest_rec.set_dest(Path(episode_dir) / "quest_recording")


def _study_log_clutch_end(
    *,
    clutch_log: dict,
    robot_pos: np.ndarray,
    robot_rot: np.ndarray,
    hand_dp: np.ndarray | None,
    hand_dR: np.ndarray | None,
    caps: dict,
    log_path: Path | None,
) -> None:
    """teleop_dev-style clutch summary for pi_study takeover diagnosis."""
    dp = (
        np.asarray(hand_dp, dtype=float).reshape(3)
        if hand_dp is not None
        else np.asarray(clutch_log.get("last_dp", np.zeros(3)), dtype=float).reshape(3)
    )
    dR = (
        np.asarray(hand_dR, dtype=float).reshape(3, 3)
        if hand_dR is not None
        else np.asarray(clutch_log.get("last_dR", np.eye(3)), dtype=float).reshape(3, 3)
    )
    ee_dp = np.asarray(robot_pos, dtype=float) - clutch_log["ee_pos0"]
    ee_dR = np.asarray(robot_rot, dtype=float) @ clutch_log["ee_rot0"].T
    from scipy.spatial.transform import Rotation as _R

    pos_err = float(np.linalg.norm(ee_dp - dp))
    rot_err = float(np.linalg.norm(_R.from_matrix(ee_dR @ dR.T).as_rotvec()))
    dur = time.monotonic() - clutch_log["t0"]
    total = max(int(clutch_log.get("total_ticks", 0)), 1)
    limited = int(clutch_log.get("limited_ticks", 0))
    max_lin = float(caps.get("max_linear_speed", 0.0))
    max_ang = float(caps.get("max_angular_speed", 0.0))
    peak_v = float(clutch_log.get("peak_hand_speed", 0.0))
    peak_w = float(clutch_log.get("peak_hand_ang", 0.0))
    pos_dir_align = ""
    dp_n = float(np.linalg.norm(dp))
    ee_dp_n = float(np.linalg.norm(ee_dp))
    if dp_n > 0.02 and ee_dp_n > 0.01:
        pos_dir_align = (
            f"  pos dir align     {float(np.dot(dp / dp_n, ee_dp / ee_dp_n)):+.2f}  "
            "(1=same direction)\n"
        )
    summary = (
        "[study-clutch] END\n"
        f"  duration          {dur:.2f} s\n"
        f"  peak hand speed   {peak_v:.3f} m/s (cap {max_lin:.2f}) "
        f"{'OVER LIMIT' if peak_v > max_lin + 1e-3 else 'within limit'}\n"
        f"  peak hand ang     {peak_w:.3f} rad/s (cap {max_ang:.2f}) "
        f"{'OVER LIMIT' if peak_w > max_ang + 1e-3 else 'within limit'}\n"
        f"  peak |hand Δpos|  {float(clutch_log.get('peak_dp_norm', 0.0)):.4f} m\n"
        f"  peak |hand Δrot|  {float(clutch_log.get('peak_dR_deg', 0.0)):.2f} deg\n"
        f"  rate-limited ticks {limited}/{total}\n"
        f"  rot-dominant ticks {int(clutch_log.get('rot_dom_ticks', 0))}/{total}\n"
        f"  fine_motion (last) {float(clutch_log.get('last_fine_scale', 1.0)):.2f}\n"
        f"  hand Δpos         {_fmt_vec3(dp)}  (robot base)\n"
        f"  EE Δpos           {_fmt_vec3(ee_dp)}\n"
        f"  |Δpos mismatch|   {pos_err:.4f} m\n"
        f"{pos_dir_align}"
        f"  |Δrot mismatch|   {np.degrees(rot_err):.2f} deg\n"
        f"  EE pos final      {_fmt_vec3(robot_pos)}"
    )
    # print(summary, flush=True)
    if log_path is not None:
        try:
            import json as _json

            with open(log_path, "a", encoding="utf-8") as fh:
                fh.write(_json.dumps({
                    "duration_s": dur,
                    "peak_hand_speed_m_s": peak_v,
                    "peak_hand_ang_rad_s": peak_w,
                    "peak_dp_norm_m": float(clutch_log.get("peak_dp_norm", 0.0)),
                    "peak_dR_deg": float(clutch_log.get("peak_dR_deg", 0.0)),
                    "limited_ticks": limited,
                    "total_ticks": total,
                    "rot_dom_ticks": int(clutch_log.get("rot_dom_ticks", 0)),
                    "last_fine_scale": float(clutch_log.get("last_fine_scale", 1.0)),
                    "pos_err_m": pos_err,
                    "rot_err_deg": float(np.degrees(rot_err)),
                    "hand_dp": [float(v) for v in dp],
                    "ee_dp": [float(v) for v in ee_dp],
                }) + "\n")
        except Exception:
            pass


def _fmt_vec3(v) -> str:
    a = np.asarray(v, dtype=float).reshape(3)
    return f"[{a[0]:+.4f}, {a[1]:+.4f}, {a[2]:+.4f}]"


def _fmt_rot_deg(R) -> str:
    from scipy.spatial.transform import Rotation as _R

    rv = _R.from_matrix(np.asarray(R, dtype=float).reshape(3, 3)).as_rotvec()
    return _fmt_vec3(np.rad2deg(rv))


def _study_clutch_log_path(save_root: Path) -> Path | None:
    if not _env_flag("STUDY_TELEOP_LOG", default=True):
        return None
    d = Path(save_root) / "clutch_logs"
    d.mkdir(parents=True, exist_ok=True)
    return d / "clutch_all.jsonl"


def _study_log_clutch_end(
    *,
    clutch_log: dict,
    robot_pos: np.ndarray,
    robot_rot: np.ndarray,
    hand_dp: np.ndarray | None,
    hand_dR: np.ndarray | None,
    caps: dict,
    log_path: Path | None,
) -> None:
    """teleop_dev-style clutch summary for pi_study takeover diagnosis."""
    dp = (
        np.asarray(hand_dp, dtype=float).reshape(3)
        if hand_dp is not None
        else np.asarray(clutch_log.get("last_dp", np.zeros(3)), dtype=float).reshape(3)
    )
    dR = (
        np.asarray(hand_dR, dtype=float).reshape(3, 3)
        if hand_dR is not None
        else np.asarray(clutch_log.get("last_dR", np.eye(3)), dtype=float).reshape(3, 3)
    )
    ee_dp = np.asarray(robot_pos, dtype=float) - clutch_log["ee_pos0"]
    ee_dR = np.asarray(robot_rot, dtype=float) @ clutch_log["ee_rot0"].T
    from scipy.spatial.transform import Rotation as _R

    pos_err = float(np.linalg.norm(ee_dp - dp))
    rot_err = float(np.linalg.norm(_R.from_matrix(ee_dR @ dR.T).as_rotvec()))
    dur = time.monotonic() - clutch_log["t0"]
    total = max(int(clutch_log.get("total_ticks", 0)), 1)
    limited = int(clutch_log.get("limited_ticks", 0))
    max_lin = float(caps.get("max_linear_speed", 0.0))
    max_ang = float(caps.get("max_angular_speed", 0.0))
    peak_v = float(clutch_log.get("peak_hand_speed", 0.0))
    peak_w = float(clutch_log.get("peak_hand_ang", 0.0))
    pos_dir_align = ""
    dp_n = float(np.linalg.norm(dp))
    ee_dp_n = float(np.linalg.norm(ee_dp))
    if dp_n > 0.02 and ee_dp_n > 0.01:
        pos_dir_align = (
            f"  pos dir align     {float(np.dot(dp / dp_n, ee_dp / ee_dp_n)):+.2f}  "
            "(1=same direction)\n"
        )
    summary = (
        "[study-clutch] END\n"
        f"  duration          {dur:.2f} s\n"
        f"  peak hand speed   {peak_v:.3f} m/s (cap {max_lin:.2f}) "
        f"{'OVER LIMIT' if peak_v > max_lin + 1e-3 else 'within limit'}\n"
        f"  peak hand ang     {peak_w:.3f} rad/s (cap {max_ang:.2f}) "
        f"{'OVER LIMIT' if peak_w > max_ang + 1e-3 else 'within limit'}\n"
        f"  peak |hand Δpos|  {float(clutch_log.get('peak_dp_norm', 0.0)):.4f} m\n"
        f"  peak |hand Δrot|  {float(clutch_log.get('peak_dR_deg', 0.0)):.2f} deg\n"
        f"  rate-limited ticks {limited}/{total}\n"
        f"  rot-dominant ticks {int(clutch_log.get('rot_dom_ticks', 0))}/{total}\n"
        f"  fine_motion (last) {float(clutch_log.get('last_fine_scale', 1.0)):.2f}\n"
        f"  hand Δpos         {_fmt_vec3(dp)}  (robot base)\n"
        f"  EE Δpos           {_fmt_vec3(ee_dp)}\n"
        f"  |Δpos mismatch|   {pos_err:.4f} m\n"
        f"{pos_dir_align}"
        f"  |Δrot mismatch|   {np.degrees(rot_err):.2f} deg\n"
        f"  EE pos final      {_fmt_vec3(robot_pos)}"
    )
    # print(summary, flush=True)
    if log_path is not None:
        try:
            import json as _json

            with open(log_path, "a", encoding="utf-8") as fh:
                fh.write(_json.dumps({
                    "duration_s": dur,
                    "peak_hand_speed_m_s": peak_v,
                    "peak_hand_ang_rad_s": peak_w,
                    "peak_dp_norm_m": float(clutch_log.get("peak_dp_norm", 0.0)),
                    "peak_dR_deg": float(clutch_log.get("peak_dR_deg", 0.0)),
                    "limited_ticks": limited,
                    "total_ticks": total,
                    "rot_dom_ticks": int(clutch_log.get("rot_dom_ticks", 0)),
                    "last_fine_scale": float(clutch_log.get("last_fine_scale", 1.0)),
                    "pos_err_m": pos_err,
                    "rot_err_deg": float(np.degrees(rot_err)),
                    "hand_dp": [float(v) for v in dp],
                    "ee_dp": [float(v) for v in ee_dp],
                }) + "\n")
        except Exception:
            pass


def _mask_rotation(delta_rot, axes: str, scale: float = 1.0):
    """Keep only the enabled base-frame axes of a delta rotation.

    roll=+X, pitch=+Y, yaw=+Z. Masking in rotation-vector space is exact for a
    single axis and a good approximation for the small per-tick deltas this
    sees; the result is re-normalised through the exponential map so it is
    always a proper rotation.
    """
    import numpy as _np
    from scipy.spatial.transform import Rotation as _R

    axes = (axes or "").strip().lower()
    if axes == "none":
        return _np.eye(3)
    if axes in ("all", "") and abs(float(scale) - 1.0) < 1e-9:
        return _np.asarray(delta_rot, dtype=float).reshape(3, 3)
    wanted = {a.strip() for a in axes.replace("+", ",").split(",") if a.strip()}
    keep = _np.array(
        [
            1.0 if ("roll" in wanted or "all" in wanted) else 0.0,
            1.0 if ("pitch" in wanted or "all" in wanted) else 0.0,
            1.0 if ("yaw" in wanted or "all" in wanted) else 0.0,
        ]
    )
    if axes in ("all", ""):
        keep = _np.ones(3)
    rotvec = _R.from_matrix(_np.asarray(delta_rot, dtype=float).reshape(3, 3)).as_rotvec()
    masked = rotvec * keep
    angle = float(_np.linalg.norm(masked))
    if angle > 1e-9 and abs(float(scale) - 1.0) > 1e-9:
        # Clamp just short of pi: a rotation vector past that wraps to the
        # opposite direction, which would reverse the arm mid-twist.
        scaled = min(angle * float(scale), 0.98 * _np.pi)
        masked = masked * (scaled / angle)
    return _R.from_rotvec(masked).as_matrix()


def _dump_dq_trace(
    trace: list[tuple[float, np.ndarray, np.ndarray]],
    rate_cap: float,
) -> None:
    """Report commanded vs measured joint rate over the ticks before a fault.

    ``joint_velocity_violation`` names neither the joint nor the speed, and
    libfranka only raises it when the motion is joined, so the trip has to be
    reconstructed after the fact. The distinction that matters is whether the
    COMMAND exceeded the cap -- our bug -- or whether the command stayed legal
    and the arm overshot it, which points at the impedance gains instead.
    """
    if len(trace) < 2:
        print("  [dq] no trace to report.")
        return
    cmd = np.vstack([row[1] for row in trace])
    meas = np.vstack([row[2] for row in trace])
    span = trace[-1][0] - trace[0][0]
    limits = np.asarray(DEFAULT_JOINT_VELOCITY_LIMITS, dtype=float)
    print(
        f"  [dq] {len(trace)} robot states over {span:.2f}s before the fault."
        f"  commanded cap {rate_cap:.2f} rad/s"
    )
    print("       joint   cmd peak   meas peak   FR3 limit   meas/cmd")
    for j in range(7):
        c_pk = float(cmd[:, j].max())
        m_pk = float(meas[:, j].max())
        print(
            f"       j{j + 1}     {c_pk:8.3f}   {m_pk:9.3f}   {limits[j]:9.3f}"
            f"   {(m_pk / c_pk if c_pk > 1e-6 else float('nan')):8.1f}x"
        )
    worst_cmd = int(np.argmax(cmd.max(axis=0)))
    worst_meas = int(np.argmax(meas.max(axis=0) / limits))
    cmd_over = float(cmd.max()) > rate_cap * 1.05
    meas_over = bool(np.any(meas.max(axis=0) > limits))
    print("       last ticks (ms before fault: worst cmd / worst meas rad/s)")
    for t, c, m in trace[-12:]:
        print(
            f"       {(trace[-1][0] - t) * 1000:7.1f}   "
            f"j{worst_cmd + 1} {c[worst_cmd]:6.3f}   j{worst_meas + 1} {m[worst_meas]:6.3f}"
        )
    if cmd_over:
        print(
            f"  [dq] VERDICT: the COMMAND broke its own cap on j{worst_cmd + 1}"
            f" ({float(cmd.max()):.3f} > {rate_cap:.2f} rad/s) — a limiter bug, not the arm."
        )
    elif meas_over:
        print(
            f"  [dq] VERDICT: the command stayed legal but MEASURED j{worst_meas + 1}"
            f" passed its FR3 limit — the arm overshot the reference, so this is"
            " impedance gains or a reference discontinuity, not the rate caps."
        )
    else:
        print(
            "  [dq] VERDICT: neither commanded nor measured rate came near a limit"
            " in this window. The trip is upstream of the joint stream — a"
            " reference the robot rejected on arrival (check the gap between"
            " references) or a different reflex reported under this name."
        )


def gripper_action_to_position(action) -> int:
    """Convert a [0, 1] gripper action (0 = open) to native Robotiq counts.

    Binarize.
    """
    return GRIPPER_MAX_POSITION if float(action) > 0.5 else 0




def ask_instruction(previous: str | None) -> str | None:
    """Ask for the episode instruction on stdin, visibly.

    This blocks the control loop while the Quest reader thread keeps printing
    connection warnings, so a bare `input()` prompt gets scrolled away and the
    operator is left waiting on a question they cannot see. Fence it instead.
    """
    suffix = f" [{previous}]" if previous else ""
    print("\n" + "=" * 60, flush=True)
    print("  EPISODE INSTRUCTION NEEDED — type it here, then press Enter.", flush=True)
    print("  (Enter alone keeps the previous one; nothing = no episode.)", flush=True)
    print("=" * 60, flush=True)
    try:
        value = input(f"  Instruction{suffix}: ").strip()
    except EOFError:
        return previous
    return value or previous


def build_observation(exterior_rgb, wrist_rgb, joint_pos, gripper_position, prompt: str) -> dict:
    """Assemble one policy request. Images are resized here to cut wire latency."""
    from pi import center_zoom_rgb

    exterior_rgb = center_zoom_rgb(exterior_rgb, _exterior_zoom())
    return {
        "observation/exterior_image_1_left": image_tools.resize_with_pad(
            exterior_rgb, POLICY_IMAGE_SIZE, POLICY_IMAGE_SIZE
        ),
        "observation/wrist_image_left": image_tools.resize_with_pad(
            wrist_rgb, POLICY_IMAGE_SIZE, POLICY_IMAGE_SIZE
        ),
        "observation/joint_position": joint_pos,
        "observation/gripper_position": np.array([gripper_position], dtype=float),
        "prompt": prompt,
    }

def compose_camera_feed(exterior_rgb, wrist_rgb, panel_h: int = 360):
    """Side-by-side live view of the two policy cameras. Returns BGR for OpenCV."""
    def panel(rgb, label: str):
        bgr = np.ascontiguousarray(rgb[..., ::-1])  # RGB -> BGR
        h, w = bgr.shape[:2]
        if h != panel_h:
            new_w = max(1, int(round(w * (panel_h / h))))
            bgr = cv2.resize(bgr, (new_w, panel_h), interpolation=cv2.INTER_AREA)
        cv2.putText(
            bgr, label, (10, 28),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 255), 2, cv2.LINE_AA,
        )
        return bgr

    left = panel(exterior_rgb, "exterior")
    right = panel(wrist_rgb, "wrist")
    return np.hstack([left, right])



USER_COLLECTION_LOG = Path("/home/clear/oopsie/user_collected_episodes.json")


def note_user_episode(episode_path) -> int:
    """Record one kept episode and print its index among everything this user collected.

    The log is shared across tasks. Amanda's older datasets are not in it.
    Skipped or deleted episodes are not recorded.
    """
    ep = Path(str(episode_path))
    episode_id = ep.parent.name
    ids: list[str] = []
    if USER_COLLECTION_LOG.is_file():
        try:
            loaded = json.loads(USER_COLLECTION_LOG.read_text())
            if isinstance(loaded, list):
                ids = [str(x) for x in loaded]
        except (OSError, ValueError):
            ids = []
    if episode_id not in ids:
        ids.append(episode_id)
        USER_COLLECTION_LOG.parent.mkdir(parents=True, exist_ok=True)
        USER_COLLECTION_LOG.write_text(json.dumps(ids, indent=2) + "\n")
    n = ids.index(episode_id) + 1
    print(f"  这是你收集的第 {n} 条。", flush=True)
    return n


def discard_episode(episode_path) -> bool:
    """Delete the whole episode directory. Used when the operator skips."""
    ep = Path(str(episode_path))
    folder = ep.parent
    if not folder.is_dir():
        print("  nothing to delete.")
        return False
    try:
        shutil.rmtree(folder)
    except OSError as exc:
        print(f"  could not delete {folder}: {exc}")
        return False
    print(f"  deleted {folder.name}")
    return True


def delete_episode(episode_path) -> bool:
    """Remove an episode's .mcap and its video sidecars. True if deleted."""
    ep = Path(str(episode_path))
    siblings = sorted(ep.parent.glob(ep.stem + "*"))   # episode_<ts>.mcap + *_video.*
    if not siblings:
        print("  nothing to delete.")
        return False
    try:
        if input("  type YES to delete: ").strip() != "YES":
            print("  kept.")
            return False
    except (EOFError, KeyboardInterrupt):
        print("\n  kept.")
        return False
    for p in siblings:
        try:
            p.unlink()
        except OSError as exc:
            print(f"  could not delete {p}: {exc}")
    print(f"  deleted {ep.stem}")
    return True


def record_timeout_failure(episode_path, instruction: str, seconds: float) -> None:
    """Write a failure outcome when an episode hits the Ctrl-C deadline."""
    if episode_path is None:
        return
    ep = Path(str(episode_path))
    outcome = {
        "instruction": instruction,
        "success": 0,
        "failure_mode": None,
        "note": f"auto: {seconds:g}s without Ctrl-C",
        "deleted": False,
    }
    meta = ep.parent / "metadata.json"
    if meta.exists():
        try:
            rec = json.loads(meta.read_text())
            rec["outcome"] = {k: v for k, v in outcome.items() if k != "instruction"}
            meta.write_text(json.dumps(rec, indent=2) + "\n")
        except (OSError, ValueError) as exc:
            print(f"  could not update metadata.json: {exc}")
    with contextlib.suppress(Exception):
        (ep.parent / f"{ep.stem}.outcome.json").write_text(json.dumps(outcome))
    with contextlib.suppress(Exception):
        repro_log.update_repro_outcome(ep, outcome)
    print("\n" + "=" * 58)
    print(f"EPISODE OUTCOME\n  {instruction}\n  {ep.name}")
    print(f"  recorded: FAIL (auto, {seconds:g}s without Ctrl-C)")
    print("=" * 58, flush=True)
    note_user_episode(ep)


def _drain_pending_stdin() -> None:
    """Drop keystrokes already sitting in the tty, without waiting for more."""
    if not sys.stdin.isatty():
        return
    while True:
        ready, _, _ = select.select([sys.stdin], [], [], 0)
        if not ready:
            return
        if not sys.stdin.read(1):
            return


def prompt_outcome(episode_path, instruction: str = "", *,
                   log_user_episode: bool = True) -> None:
    """Ask success/failure/delete/skip after an episode; write outcome + update repro.

    ``log_user_episode=False`` keeps the episode out of USER_COLLECTION_LOG,
    which lists MODE=policy rollouts only.
    """
    if episode_path is None:
        return
    if not sys.stdin.isatty():                       # never hang a piped/batch run
        print("  outcome prompt skipped (stdin not interactive)")
        return
    ep = Path(str(episode_path))
    outcome = {"instruction": instruction, "success": -1,
               "failure_mode": None, "note": "", "deleted": False}

    def _save_metadata_outcome():
        # metadata.json sits in the episode folder next to the .mcap. Updated
        # rather than rewritten so the recorder's summary fields survive.
        meta = ep.parent / "metadata.json"
        if not meta.exists():
            return
        try:
            rec = json.loads(meta.read_text())
            rec["outcome"] = {k: v for k, v in outcome.items() if k != "instruction"}
            meta.write_text(json.dumps(rec, indent=2) + "\n")
        except (OSError, ValueError) as exc:
            print(f"  could not update metadata.json: {exc}")
    print("\n" + "=" * 58)
    print(f"EPISODE OUTCOME\n  {instruction}\n  {ep.name}")
    # The key that stopped the episode can still be sitting in the tty buffer.
    # Drop it so Enter-to-stop does not also delete the episode.
    _drain_pending_stdin()
    try:
        s = input("  success? [1=success / 0=fail / Enter=delete]: ").strip()
        if s == "":
            discard_episode(ep)
            print("=" * 58, flush=True)
            return
        if s.lower() in ("d", "delete"):
            if delete_episode(ep):
                outcome["deleted"] = True
                with contextlib.suppress(Exception):
                    repro_log.update_repro_outcome(ep, outcome)
                _save_metadata_outcome()
                print("=" * 58, flush=True)
                return
            s = input("  success? [1=success / 0=fail / Enter=delete]: ").strip()
            if s == "":
                discard_episode(ep)
                print("=" * 58, flush=True)
                return
        if s in ("0", "1"):
            outcome["success"] = int(s)
    except (EOFError, KeyboardInterrupt):
        print("\n  (outcome left unlabeled)", flush=True)
    if not outcome["deleted"]:
        with contextlib.suppress(Exception):
            (ep.parent / f"{ep.stem}.outcome.json").write_text(json.dumps(outcome))
        with contextlib.suppress(Exception):
            repro_log.update_repro_outcome(ep, outcome)
        _save_metadata_outcome()
    verdict = {1: "SUCCESS", 0: "FAIL"}.get(outcome["success"], "unlabeled")
    extra = f" ({outcome['failure_mode']})" if outcome["failure_mode"] else ""
    print(f"  recorded: {verdict}{extra}")
    print("=" * 58, flush=True)
    if outcome["success"] in (0, 1) and log_user_episode:
        note_user_episode(ep)

#for logging published parameters:

def _wait_rgb(camera, timeout_s: float = 2.0):
    """Poll until a camera has an RGB frame or timeout. Returns (rgb, age_s) or None."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        frame = camera.get_latest_rgb()
        if frame is not None and frame[0] is not None:
            return frame
        time.sleep(0.02)
    return None


def write_episode_repro(
    *,
    episode_path,
    instruction: str,
    cfg: ConfigDict,
    cameras: dict,
    exterior_name: str,
    wrist_name: str,
    policy_depth_mode: str,
    policy_info: dict,
    runtime: dict,
) -> None:
    """Capture first frames + write ``<stem>.repro.json`` for an episode start."""
    ep = Path(str(episode_path))
    ext_frame = _wait_rgb(cameras[exterior_name]) if exterior_name in cameras else None
    wrist_frame = _wait_rgb(cameras[wrist_name]) if wrist_name in cameras else None
    first_frames = repro_log.save_first_frames(
        ep,
        exterior_rgb=None if ext_frame is None else ext_frame[0],
        wrist_rgb=None if wrist_frame is None else wrist_frame[0],
        exterior_name=exterior_name,
        wrist_name=wrist_name,
    )
    for key in ("exterior", "wrist"):
        name = first_frames.get(key)
        if name:
            first_frames[f"{key}_sha256"] = repro_log.file_sha256(ep.parent / name)

    cam_cfg = cfg.get("cameras", {}) or {}
    camera_rows = []
    for role, name in (("exterior", exterior_name), ("wrist", wrist_name)):
        named = cam_cfg.get(name, {}) if hasattr(cam_cfg, "get") else {}
        if not isinstance(named, dict):
            named = dict(named) if named else {}
        camera_rows.append(
            repro_log.camera_entry(
                role=role,
                name=name,
                cfg_cam=named,
                camera=cameras.get(name),
                depth_mode_effective=policy_depth_mode,
            )
        )

    record = repro_log.build_repro_record(
        episode_path=ep,
        instruction=instruction,
        repo_dir=Path(__file__).resolve().parent,
        resolved_config=repro_log.unwrap_config(cfg),
        policy=policy_info,
        runtime=runtime,
        cameras=camera_rows,
        first_frames=first_frames,
        hardware={
            "robot_ip": cfg.robot.ip,
            "gripper_enabled": bool((cfg.get("gripper") or {}).get("enabled", False)),
        },
    )
    path = repro_log.write_repro(ep, record)
    saved = [k for k in ("exterior", "wrist") if first_frames.get(k)]
    # print(f"  [repro] wrote {path.name} (first frames: {', '.join(saved) or 'none'})")



# The websocket policy client is not assumed thread-safe. The control path and
# the takeover preview both call infer(), and an authority switch can put them
# close together, so both go through this.
_INFER_LOCK = threading.Lock()


def run_stroop_only(cfg: ConfigDict, *, prompt: str = "", path_name: str | None = None):
    """MODE=sec_base: headset Stroop only — no robot, cameras, or policy.

    Words start immediately for unlimited practice. Long-press B (or type ``f``)
    begins the scored block (resets the X count). That block ends after exactly
    ``STROOP_X_TARGET`` (default **15**) left-controller X answers, or earlier
    on long-press B. Hitting the X target exits MODE=sec_base.
    """
    prompt = str(prompt).strip()

    # Study protocol: 15 X answers. Override only for debugging.
    x_target = int(os.environ.get("STROOP_X_TARGET", "15"))
    if x_target < 1:
        raise ValueError(f"STROOP_X_TARGET must be >= 1, got {x_target}")

    pic = cfg.pi
    nonex_dir = os.environ.get("NONEX_STUDY_DIR", "").strip()
    if nonex_dir:
        save_root = Path(nonex_dir)
    else:
        save_root = Path(study_save_dir(cfg, "sec_base", path_name=path_name))
    save_root.mkdir(parents=True, exist_ok=True)
    quest_rec = _start_quest_recorder(save_root)

    operator_pref = str(
        os.environ.get("PI_OPERATOR", pic.get("operator", "ar"))
    ).strip().lower()
    if operator_pref not in ("ar", "adb"):
        raise ValueError(f"pi.operator must be 'ar' or 'adb', got {operator_pref!r}")

    os.environ["AR_ADJUST_MODE"] = (
        os.environ.get("AR_ADJUST_MODE", "direct").strip() or "direct")
    os.environ.setdefault("AR_IGNORE_COMMAND_BUTTONS", "1")
    os.environ.setdefault("SEC", "1")
    os.environ.setdefault("LIVE_INTERVENTION", "1")

    ar_dir = str(Path(__file__).resolve().parent / "ar_viz")
    if ar_dir not in sys.path:
        sys.path.insert(0, ar_dir)

    if operator_pref == "ar":
        try:
            from quest_launch import launch_arattempt
        except ImportError:
            from ar_viz.quest_launch import launch_arattempt  # type: ignore
        launch_arattempt()

    bridge = None
    try:
        if operator_pref != "ar":
            raise RuntimeError("pi.operator=adb — Teleop APK owns the headset")
        from ar_viz_bridge import ARVizBridge

        bridge = ARVizBridge()
        bridge.set_policy_action_space("joint_position")
        bridge.set_ghosts_enabled(False)
        bridge.set_authority("idle")
        bridge.set_intervention_active(False)
        bridge.set_place_adjust(False)
        bridge.set_task_prompt(prompt or "SECONDARY TASK")
        if hasattr(bridge, "set_study_mode"):
            bridge.set_study_mode("sec_base")
        # Practice immediately: words on, no scored autostop / no log yet.
        if hasattr(bridge, "enable_stroop_x_autostop"):
            bridge.enable_stroop_x_autostop(False, target=x_target)
        if hasattr(bridge, "set_stroop_scoring"):
            bridge.set_stroop_scoring(False)
        if hasattr(bridge, "set_stroop_session"):
            bridge.set_stroop_session(True)
        bridge.set_status_note(
            f"practice · hold B to start score ({x_target} X)")
        if hasattr(bridge, "refresh_sec_base_status_note"):
            bridge.refresh_sec_base_status_note(0)
        print(
            "  [sec_base] practice ON — words appear now; "
            f"long-press B (or f) starts the scored {x_target} X",
            flush=True,
        )
    except Exception as exc:
        print(f"[ar_viz] not started ({exc}); MODE=sec_base needs the headset bridge")
        raise

    operator = None
    if bridge is not None and operator_pref == "ar":
        net = getattr(bridge, "oculus_controller", lambda: None)()
        if net is not None:
            from clear_franka.operator_input import VrTakeoverOperatorInput
            try:
                from ar_network_controller import NetworkOculusAsMouseDevice
            except ImportError:
                from ar_viz.ar_network_controller import (  # type: ignore
                    NetworkOculusAsMouseDevice,
                )

            oc = cfg.teleop.oculus
            # Same teleop_dev room-fixed bake as MODE=1–3 (swap X↔Y, negate Y).
            if hasattr(net, "configure_room_fixed"):
                net.configure_room_fixed(dict(oc))
            if hasattr(net, "configure_direct_filter"):
                net.configure_direct_filter(dict(oc))
            device = NetworkOculusAsMouseDevice(net)
            operator = VrTakeoverOperatorInput(
                device,
                name="ARAttempt (stroop-only)",
                reset_long_press_s=RESET_LONG_PRESS_S,
                stop_hold_s=float(oc.get("stop_hold_s", RESET_LONG_PRESS_S)),
            )
    if operator is None:
        operator = make_operator_input(cfg, reset_long_press_s=RESET_LONG_PRESS_S)
        print("  Operator: Teleop APK fallback (MODE=sec_base stroop-only)")
    operator.start()

    print(f"{operator.name} study ready (MODE=sec_base — Stroop only, no robot).")
    if prompt:
        print(f'  Instruction (HUD): "{prompt}"')
    print(f"  Session logs → {save_root}")
    print(
        f"  MODE=sec_base: practice now; long-press B → scored block "
        f"(ends after {x_target} X, or long-press B).",
        flush=True,
    )
    print("  Press Ctrl-C to stop.")
    # print(
    #     f"  Logs: STUDY_TELEOP_LOG={'on' if _env_flag('STUDY_TELEOP_LOG', default=True) else 'off'} "
    #     f"AR_TELEOP_DEBUG={'on' if _env_flag('AR_TELEOP_DEBUG', default=True) else 'off'} "
    #     f"(set =0 to quiet).",
    #     flush=True,
    # )

    episode_index = 0
    stroop_active = False
    # Dedicated X-answer counter for this block (HUD + stop). Not trial ids.
    x_answers = 0
    episode_t0: float | None = None
    episode_path: Path | None = None
    stop_reason = ""
    done = False

    def _hud(note: str | None = None) -> None:
        nonlocal x_answers
        if note is None:
            if stroop_active:
                x_answers = int(
                    bridge.stroop_x_count()
                    if hasattr(bridge, "stroop_x_count")
                    else bridge.x_press_count()
                )
                note = f"X {x_answers}/{x_target}"
            else:
                n = int(
                    bridge.stroop_x_count()
                    if hasattr(bridge, "stroop_x_count")
                    else bridge.x_press_count()
                )
                note = f"practice {n} · hold B to start score ({x_target} X)"
        bridge.set_status_note(note)

    def _buzz(started: bool) -> None:
        pattern = getattr(operator, "pulse_haptic_pattern", None)
        if callable(pattern):
            pattern(1 if started else 2)
        else:
            bridge.send_haptic(1 if started else 2)

    def _start_block() -> None:
        nonlocal episode_index, stroop_active, episode_t0, episode_path, stop_reason
        nonlocal x_answers
        episode_index += 1
        stroop_active = True
        x_answers = 0
        stop_reason = ""
        episode_t0 = time.time()
        # End practice → scored: zero X while autostop is still off, then arm
        # scoring + rising-edge Stroop (avoids autostop on leftover practice Xs).
        if hasattr(bridge, "enable_stroop_x_autostop"):
            bridge.enable_stroop_x_autostop(False, target=x_target)
        if hasattr(bridge, "set_stroop_session"):
            bridge.set_stroop_session(False)
        bridge.reset_x_press_count()
        bridge.mark_stroop_epoch()
        stamp = time.strftime("%Y%m%d_%H%M%S")
        episode_path = save_root / f"{stamp}_stroop"
        episode_path.mkdir(parents=True, exist_ok=True)
        _quest_rec_set_episode(quest_rec, episode_path)
        meta = {
            "script": "pi_study.py",
            "study_mode": "sec_base",
            "study_condition": "cond_sec_base",
            "study_episode": episode_index,
            "prompt": prompt,
            "stroop": True,
            "robot": False,
            "x_target": x_target,
            "x_presses": 0,
            "started_unix": episode_t0,
        }
        (episode_path / "metadata.json").write_text(
            json.dumps(meta, indent=2) + "\n")
        if hasattr(bridge, "set_stroop_scoring"):
            bridge.set_stroop_scoring(True)
        if hasattr(bridge, "enable_stroop_x_autostop"):
            bridge.enable_stroop_x_autostop(True, target=x_target)
        bridge.set_stroop_session(True)
        # idle (not human): short "IDLE CONTROL" leaves room for status_note
        # "X N/15"; USER CONTROL (...) often clips the count off the HUD.
        bridge.set_authority("idle")
        bridge.set_intervention_active(False)
        bridge.set_task_prompt(prompt or "SECONDARY TASK")
        _begin_sec_test_log(
            bridge,
            episode_path,
            study_mode="sec_base",
            episode_index=episode_index,
            prompt=prompt,
        )
        if hasattr(bridge, "refresh_sec_base_status_note"):
            bridge.refresh_sec_base_status_note(0)
        else:
            _hud()
        _buzz(started=True)
        print(
            f"  Scored Stroop block {episode_index} ON → {episode_path} "
            f"(target {x_target} X; counting from 0)",
            flush=True,
        )

    def _stop_block(*, reason: str = "long_press_b") -> None:
        nonlocal stroop_active, episode_t0, episode_path, stop_reason
        # Drop Stroop on the payload first so the headset stops immediately.
        if hasattr(bridge, "set_stroop_scoring"):
            bridge.set_stroop_scoring(False)
        if hasattr(bridge, "enable_stroop_x_autostop"):
            bridge.enable_stroop_x_autostop(False)
        bridge.set_stroop_session(False)
        bridge.set_authority("idle")
        ended = time.time()
        duration = None if episode_t0 is None else ended - episode_t0
        x_count = bridge.x_press_count()
        answered = (
            bridge.stroop_answered_count()
            if hasattr(bridge, "stroop_answered_count")
            else x_count
        )
        stop_reason = reason
        if episode_path is not None:
            meta_path = episode_path / "metadata.json"
            try:
                rec = json.loads(meta_path.read_text()) if meta_path.exists() else {}
            except (OSError, ValueError):
                rec = {}
            rec.update({
                "ended_unix": ended,
                "duration_s": None if duration is None else round(duration, 3),
                "x_presses": int(x_count),
                **_stroop_episode_metadata(bridge),
                "x_target": x_target,
                "stop_reason": reason,
            })
            meta_path.write_text(json.dumps(rec, indent=2) + "\n")
            _finalize_stroop_episode(
                bridge,
                episode_path,
                study_mode="sec_base",
                episode_index=episode_index,
                prompt=prompt,
                stop_reason=reason,
            )
        stroop_active = False
        episode_t0 = None
        episode_path = None
        _hud(note="done")
        _buzz(started=False)
        print(
            f"  Stroop block {episode_index} OFF"
            f" ({x_count}/{x_target} X, answered_trials={answered}"
            + (f", {duration:.1f}s" if duration is not None else "")
            + f", reason={reason})",
            flush=True,
        )

    terminal_keys = TerminalMWatcher()
    terminal_keys.start()
    exit_ok = False
    try:
        last_x = 0
        last_practice_x = -1
        while not done:
            # Bridge auto-stop (X target) can fire on the socket thread; always
            # honor it so we exit even if this loop was mid-poll.
            if (
                stroop_active
                or (
                    hasattr(bridge, "stroop_complete")
                    and bridge.stroop_complete()
                )
            ):
                wait = getattr(bridge, "wait_x_press", None)
                if callable(wait) and stroop_active:
                    n = wait(after=last_x, timeout_s=0.05)
                else:
                    n = bridge.x_press_count()
                    time.sleep(0.02)
                if n != last_x:
                    x_answers = int(n)
                    print(f"  [stroop] X {x_answers}/{x_target}", flush=True)
                    last_x = n
                    _hud()
                hit_target = bool(n >= x_target)
                if hasattr(bridge, "stroop_complete") and bridge.stroop_complete():
                    hit_target = True
                if hit_target:
                    if hasattr(bridge, "take_stroop_complete"):
                        bridge.take_stroop_complete()
                    print(
                        f"  [stroop] reached {x_target} — ending MODE=sec_base now.",
                        flush=True,
                    )
                    if stroop_active:
                        _stop_block(reason="x_target")
                    else:
                        # Bridge already dropped Stroop; still write metadata.
                        with contextlib.suppress(Exception):
                            bridge.set_stroop_session(False)
                            bridge.set_authority("idle")
                    done = True
                    print(
                        f"  MODE=sec_base complete after {max(n, x_target)} X "
                        f"(target {x_target}) — exiting.",
                        flush=True,
                    )
                    break
            else:
                # Practice: keep words running; refresh practice HUD on X.
                wait = getattr(bridge, "wait_x_press", None)
                if callable(wait):
                    n = wait(after=max(0, last_practice_x), timeout_s=0.05)
                else:
                    n = bridge.x_press_count()
                    time.sleep(0.02)
                if n != last_practice_x:
                    last_practice_x = n
                    _hud()
            command = operator.poll()
            if terminal_keys.take_f():
                if command is None:
                    command = OperatorCommand(
                        translation=np.zeros(3, dtype=float),
                        rotation=np.zeros(3, dtype=float),
                        motion_enabled=False,
                        motion_frame="base",
                        toggle_recording=True,
                    )
                else:
                    command = dataclasses.replace(
                        command, toggle_recording=True,
                    )
            if command is None:
                if not stroop_active and _PI_IDLE_SLEEP > 0.0:
                    time.sleep(_PI_IDLE_SLEEP)
                continue
            if command.toggle_recording:
                if stroop_active:
                    _stop_block(reason="long_press_b")
                    done = True
                    print(
                        "  MODE=sec_base stopped early (long-press B / terminal f).",
                        flush=True,
                    )
                    break
                else:
                    last_x = 0
                    last_practice_x = -1
                    _start_block()
            # Ignore takeover taps, grip teleop, and reset chords — no robot.
    except KeyboardInterrupt:
        print("\n  Interrupted.")
        raise SystemExit(130)
    finally:
        terminal_keys.close()
        if stroop_active:
            with contextlib.suppress(Exception):
                _stop_block(reason="interrupt")
        with contextlib.suppress(Exception):
            if hasattr(bridge, "set_stroop_scoring"):
                bridge.set_stroop_scoring(False)
            bridge.set_stroop_session(False)
            bridge.set_authority("idle")
        if quest_rec is not None:
            with contextlib.suppress(Exception):
                quest_rec.close()
        operator.close()
    # Target hit or early B/f — leave the process (same end as Ctrl-C).
    raise SystemExit(0)


class _TerminalOnlyOperator:
    """Polls nothing — episode control is via ``TerminalMWatcher`` only."""

    name = "terminal (m)"

    def start(self) -> None:
        pass

    def close(self) -> None:
        pass

    def poll(self):
        return None

    @contextlib.contextmanager
    def quiet(self):
        yield


class _PolicyEpisodeOperator:
    """Merge headset B-hold with terminal ``m``; strip all takeover gestures."""

    def __init__(self, base, terminal_m: TerminalMWatcher):
        self._base = base
        self._terminal_m = terminal_m
        self.name = getattr(base, "name", "terminal (m)")

    def start(self) -> None:
        start = getattr(self._base, "start", None)
        if callable(start):
            start()

    def close(self) -> None:
        close = getattr(self._base, "close", None)
        if callable(close):
            close()

    @contextlib.contextmanager
    def quiet(self):
        quiet = getattr(self._base, "quiet", None)
        if callable(quiet):
            with quiet():
                yield
        else:
            yield

    def poll(self):
        if self._terminal_m.take() or self._terminal_m.take_f():
            return OperatorCommand(
                translation=np.zeros(3, dtype=float),
                rotation=np.zeros(3, dtype=float),
                motion_enabled=False,
                motion_frame="base",
                toggle_recording=True,
            )
        cmd = self._base.poll() if self._base is not None else None
        if cmd is None:
            # pi_collection's loop skips ticks when poll() is None; without a
            # headset sample stream that leaves 0 recorder steps even while π
            # and the cameras run. A neutral command keeps stepping.
            return _policy_neutral_command()
        return dataclasses.replace(
            cmd,
            motion_enabled=False,
            authority_toggled=False,
            reset_requested=False,
            reset_held=False,
        )


def _wait_for_policy_episode_start(
    operator, terminal_m: TerminalMWatcher, bridge, robot, reset_joint_config,
    *, episode_index: int,
) -> bool:
    """Start the next episode as soon as homing has finished.

    ``t`` / short B are not required. Leftover ``f`` from the previous stop is
    dropped so it does not immediately end the new episode.
    """
    del operator, robot, reset_joint_config
    next_index = max(1, int(episode_index) + 1)
    if terminal_m is not None:
        getattr(terminal_m, "take_t", lambda: False)()
        getattr(terminal_m, "take_f", lambda: False)()
        getattr(terminal_m, "take", lambda: False)()
    if bridge is not None:
        bridge.set_status_note(f"auto-start episode {next_index}")
    print(f"  Homed — starting episode {next_index}.", flush=True)
    return True


def run_policy_study(
    cfg: ConfigDict,
    *,
    prompt: str,
    log_outcome: bool = False,
    path_name: str | None = None,
    ckpt_id: int | str | None = None,
):
    """MODE=policy: unattended π rollouts, headset optional.

    Terminal ``f``/``m`` and headset long-press B both home the arm, then start (or
    end and chain) an episode. No human takeover is possible. With
    ``log_outcome=True`` (``LOG=outcome``), ask success/fail/delete after each
    episode. Optional ``path_name`` (CLI ``PATH=...``) saves under ``data_study/<name>/``.
    Optional ``ckpt_id`` (CLI ``CKPT=1|2|3|all``): fixed fine-tune, blind balanced
    mix of the three ``cond*_gpos_both`` checkpoints, or omit for
    pretrained pi05_droid.
    """
    import pi_collection as picoll
    from zero_franky import Robot

    prompt = str(prompt)
    episode_timeout_s = _policy_episode_timeout_s()
    pic = cfg.pi
    gc = cfg.get("gripper", {})
    control_period = 1.0 / float(pic.get("control_hz", 15.0))
    open_loop_horizon = int(pic.get("open_loop_horizon", 8))
    max_joint_delta = float(pic.get("max_joint_delta", 0.2))
    frame_stale_s = float(pic.get("frame_stale_s", 0.5))
    gripper_stale_s = float(pic.get("gripper_stale_s", 0.5))
    exterior_name = str(pic.get("exterior_camera", "third_person"))
    wrist_name = str(pic.get("wrist_camera", "hand"))
    lower_limits = np.asarray(DEFAULT_LOWER_JOINT_LIMITS, dtype=float)
    upper_limits = np.asarray(DEFAULT_UPPER_JOINT_LIMITS, dtype=float)
    reset_joint_config = np.asarray(
        pic.get("reset_joint_config", cfg.teleop.reset_joint_config), dtype=float)
    stop_hold_s = float(cfg.teleop.oculus.get("stop_hold_s", RESET_LONG_PRESS_S))

    policy_host = str(pic.get("host", "0.0.0.0"))
    policy_port_default = int(pic.get("port", 8000))
    ckpt_blind = ckpt_id == "all"
    ckpt_chooser: BalancedCkptChooser | None = None
    active_blind_ckpt: int | None = None
    fixed_ckpt_id: int | None = ckpt_id if isinstance(ckpt_id, int) else None

    if ckpt_blind:
        # Validate pool dirs exist up front.
        for _cid in _STUDY_CKPT_ALL_IDS:
            resolve_study_ckpt(_cid)
        ckpt_chooser = BalancedCkptChooser(_STUDY_CKPT_ALL_IDS)
        print(
            f"  [ckpt] CKPT=all — blind balanced mix of {_study_ckpt_all_label()} "
            f"(ids={list(_STUDY_CKPT_ALL_IDS)})",
            flush=True,
        )
        print(
            f"  [ckpt] One server on {policy_host}:{_STUDY_CKPT_SWAP_PORT}; "
            "weights hot-swap between episodes (GPU cannot hold all at once).",
            flush=True,
        )
        print(
            "  [ckpt] Prep with: $HOME/amandasj/inference/serve_all.sh",
            flush=True,
        )
        print(
            "  [ckpt] Which fine-tune runs is hidden during the session; "
            "counts + ids are written to episode metadata only.",
            flush=True,
        )
        ckpt = resolve_study_ckpt(_STUDY_CKPT_ALL_IDS[0])  # placeholder
    else:
        ckpt = resolve_study_ckpt(fixed_ckpt_id)
        if ckpt["id"] is not None:
            print(
                f"  [ckpt] CKPT={ckpt['id']} → {ckpt['dir_name']} "
                f"({ckpt['path']})",
                flush=True,
            )
            print(
                f"  [ckpt] Serve it first if not already: "
                f"$HOME/amandasj/inference/serve.sh {ckpt['cond']}",
                flush=True,
            )
        else:
            print(
                "  [ckpt] pretrained pi05_droid "
                "(serve with: OPENPI_LOG_HIDDEN=1 uv run scripts/serve_policy.py "
                "--env DROID)",
                flush=True,
            )

    show_feed = os.environ.get("SHOW", os.environ.get("show", "1")) \
        .strip().lower() not in ("", "0", "false", "no")
    save_root = Path(study_save_dir(cfg, "policy", path_name=path_name))
    save_root.mkdir(parents=True, exist_ok=True)
    quest_rec = _start_quest_recorder(save_root)
    feed_jpg = save_root / "pi_study_policy_feed.jpg"
    window = "pi study policy feed"
    feed_state = {"warned": False}

    os.environ["AR_ADJUST_MODE"] = (
        os.environ.get("AR_ADJUST_MODE", "direct").strip() or "direct")
    os.environ.setdefault("AR_IGNORE_COMMAND_BUTTONS", "1")
    os.environ.setdefault("SEC", "1")
    os.environ.setdefault("LIVE_INTERVENTION", "1")
    ar_dir = str(Path(__file__).resolve().parent / "ar_viz")
    if ar_dir not in sys.path:
        sys.path.insert(0, ar_dir)

    # Headset optional: bridge TCP serves AR if Quest connects; no ARAttempt launch.
    bridge = None
    try:
        from ar_viz_bridge import ARVizBridge

        bridge = ARVizBridge()
        bridge.set_policy_action_space("joint_position")
        bridge.set_ghosts_enabled(False)
        bridge.set_authority("idle")
        bridge.set_intervention_active(False)
        bridge.set_place_adjust(False)
        bridge.set_task_prompt(prompt)
        bridge.set_status_note("ep number: 0 · type f/m to start")
    except Exception as exc:
        print(f"[ar_viz] not started ({exc}); continuing without AR")

    robot = Robot(cfg.robot.ip)
    robot.recover_from_errors()

    base_operator = None
    if bridge is not None:
        net = getattr(bridge, "oculus_controller", lambda: None)()
        if net is not None:
            from clear_franka.operator_input import VrTakeoverOperatorInput
            try:
                from ar_network_controller import NetworkOculusAsMouseDevice
            except ImportError:
                from ar_viz.ar_network_controller import (  # type: ignore
                    NetworkOculusAsMouseDevice,
                )
            oc = cfg.teleop.oculus
            # Same teleop_dev room-fixed bake as run_inference (swap X↔Y, negate Y).
            if hasattr(net, "configure_room_fixed"):
                net.configure_room_fixed(dict(oc))
            if hasattr(net, "configure_direct_filter"):
                net.configure_direct_filter(dict(oc))
            if hasattr(net, "configure_wrist_joystick"):
                net.configure_wrist_joystick(dict(oc))
            device = NetworkOculusAsMouseDevice(net)
            base_operator = VrTakeoverOperatorInput(
                device,
                name="ARAttempt (policy study)",
                reset_long_press_s=RESET_LONG_PRESS_S,
                stop_hold_s=float(oc.get("stop_hold_s", RESET_LONG_PRESS_S)),
            )
    if base_operator is None:
        base_operator = _TerminalOnlyOperator()
        print("  No headset operator — terminal 'f'/'m' only.")
    else:
        base_operator.start()
        print(f"  {base_operator.name}: hold B or type 'f'/'m' to start/end episodes.")

    terminal_m = TerminalMWatcher()
    terminal_m.start()
    operator = _PolicyEpisodeOperator(base_operator, terminal_m)

    from clear_franka.camera import (
        enabled_camera_names,
        get_camera_config,
        make_zed_camera,
    )

    # Study robot modes always record rgb (MP4 sidecars + JPEG in the mcap).
    # MODE=sec_base is the only arm that skips this (no robot / cameras).
    configured_record = str(pic.get("record", "rgb"))
    record_mode = "rgb"
    if configured_record != "rgb":
        print(
            f"  [study] forcing pi.record=rgb (config had {configured_record!r})",
            flush=True,
        )
    record_cameras = True
    camera_format = "rgb"
    policy_depth_mode = str(pic.get("depth_mode", "NONE"))

    camera_names = enabled_camera_names(cfg, include=(exterior_name, wrist_name))
    missing_serial = [
        name for name in camera_names
        if get_camera_config(cfg, name).get("serial_number") in (None, "", "null")
        and len(camera_names) > 1
    ]
    if missing_serial:
        raise ValueError(
            "Multiple ZED cameras are enabled; set camera.cameras.<name>."
            "serial_number for " + ", ".join(missing_serial)
        )
    use_d415_exterior = os.environ.get("EXTERIOR", "zed").strip().lower() == "d415"
    zed_names = [
        name for name in camera_names
        if not (use_d415_exterior and name == exterior_name)
    ]
    cameras = {}
    for name in zed_names:
        cameras[name] = make_zed_camera(cfg, name, depth_mode=policy_depth_mode)
        cameras[name].run()
    if use_d415_exterior:
        from clear_franka.realsense_camera import D415_SERIAL, RealSenseColorCamera

        cameras[exterior_name] = RealSenseColorCamera(
            serial=D415_SERIAL, name=exterior_name)
        cameras[exterior_name].run()
    for name in (exterior_name, wrist_name):
        if name not in cameras:
            raise ValueError(
                f"Policy camera {name!r} is not among the enabled cameras: "
                f"{sorted(cameras)}"
            )
        cameras[name].start_rgb_stream()
    if use_d415_exterior:
        print(
            f"  Policy third-person input: RealSense D415 ({D415_SERIAL}). "
            "Wrist stays ZED."
        )
    else:
        print("  Policy third-person input: ZED third_person.")
    print(f"  Cameras ready: {', '.join(cameras)}.")
    print("  Recording: rgb (MP4 per camera + JPEG frames in mcap).", flush=True)

    model_cfg = dict(pic.get("model") or {})

    def _policy_info_for(ckpt_info: dict, client, *, port: int) -> dict:
        try:
            server_metadata = repro_log.json_safe(client.get_server_metadata())
        except Exception as exc:
            server_metadata = {"error": str(exc)}
        if ckpt_info["id"] is not None:
            ckpt_path_str = str(ckpt_info["path"])
            policy_name = ckpt_info["name"]
            policy_config = ckpt_info["config"]
            policy_checkpoint = ckpt_path_str
            policy_checkpoint_local = ckpt_path_str
        else:
            policy_name = model_cfg.get("name")
            policy_config = model_cfg.get("config")
            policy_checkpoint = model_cfg.get("checkpoint")
            policy_checkpoint_local = model_cfg.get("checkpoint_local")
            if os.environ.get("ACTION") == "jointpos":
                policy_name = "pi05_droid_jointpos"
                policy_config = "pi05_droid_jointpos"
                policy_checkpoint = "gs://openpi-assets/checkpoints/pi05_droid_jointpos"
                policy_checkpoint_local = None
        action_space = (
            "absolute_joint_position"
            if os.environ.get("ACTION") == "jointpos"
            else "joint_velocity"
        )
        return {
            "framework": "openpi",
            "name": policy_name,
            "config": policy_config,
            "checkpoint": policy_checkpoint,
            "checkpoint_local": policy_checkpoint_local,
            "checkpoint_local_sha256": repro_log.file_sha256(policy_checkpoint_local),
            "host": policy_host,
            "port": int(port),
            "action_space": action_space,
            "server_metadata": server_metadata,
            "study_ckpt": ckpt_info["id"],
            "study_ckpt_label": ckpt_info["label"],
            "study_ckpt_cond": ckpt_info["cond"],
            "study_ckpt_dir": ckpt_info["dir_name"],
            "study_ckpt_path": (
                str(ckpt_info["path"]) if ckpt_info["path"] is not None else None
            ),
            "study_ckpt_blind": bool(ckpt_blind),
        }

    if ckpt_blind:
        policy_port = _STUDY_CKPT_SWAP_PORT
        # Connect to whatever serve_all.sh left on the port; first episode may swap.
        policy_client = websocket_client_policy.WebsocketClientPolicy(
            policy_host, policy_port)
        policy_info = _policy_info_for(ckpt, policy_client, port=policy_port)
        # If serve_all left cond1 up, avoid an immediate reload when first pick is 1.
        try:
            _meta = str(policy_client.get_server_metadata() or "")
        except Exception:
            _meta = ""
        for _cid in _STUDY_CKPT_ALL_IDS:
            _cond = _STUDY_CKPT_MAP[_cid][0]
            if f"pi05_marker_{_cond}_" in _meta or f"_{_cond}_both" in _meta:
                active_blind_ckpt = _cid
                break
        print(
            f"  [ckpt] connected to {policy_host}:{policy_port} "
            "(episode picks stay blind; swap if needed)",
            flush=True,
        )
    else:
        policy_port = policy_port_default
        policy_client = websocket_client_policy.WebsocketClientPolicy(
            policy_host, policy_port)
        print(f"  Policy server: {policy_host}:{policy_port}")
        policy_info = _policy_info_for(ckpt, policy_client, port=policy_port)
        print(
            f"  Policy model: {policy_info.get('name') or '(unset)'} "
            f"config={policy_info.get('config') or '(unset)'} "
            f"checkpoint={policy_info.get('checkpoint') or '(unset)'} "
            f"study_ckpt={policy_info.get('study_ckpt_label')}",
            flush=True,
        )

    repro_runtime = {
        "script": "pi_study.py",
        "study_mode": "policy",
        "study_ckpt": ckpt["id"],
        "study_ckpt_label": ckpt["label"],
        "study_ckpt_cond": ckpt["cond"],
        "study_ckpt_dir": ckpt["dir_name"],
        "study_ckpt_path": str(ckpt["path"]) if ckpt["path"] is not None else None,
        "study_ckpt_blind": bool(ckpt_blind),
        "human_control": False,
        "control_hz": float(pic.get("control_hz", 15.0)),
        "open_loop_horizon": open_loop_horizon,
        "max_joint_delta": max_joint_delta,
        "frame_stale_s": frame_stale_s,
        "gripper_stale_s": gripper_stale_s,
        "depth_mode": policy_depth_mode,
        "record_mode": record_mode,
        "camera_format": camera_format,
        "policy_image_size": POLICY_IMAGE_SIZE,
        "exterior_zoom": _exterior_zoom(),
        "joint_stiffness": list(pic.get("joint_stiffness", [])),
        "joint_damping": list(pic.get("joint_damping", [])),
        "reset_joint_config": reset_joint_config.tolist(),
        "period": float(pic.get("period", 0.001)),
        "exterior_camera": exterior_name,
        "wrist_camera": wrist_name,
    }

    extrinsics_metadata = {}
    for cam_name in cameras:
        ext_path = (cfg.get("cameras", {}).get(cam_name, {}) or {}).get(
            "extrinsics_path")
        try:
            with open(ext_path) as handle:
                extrinsics_metadata[f"extrinsics_{cam_name}"] = handle.read()
        except (OSError, TypeError):
            print(f"  [recorder] No extrinsics for {cam_name}; not embedded.")

    recorder_cfg = cfg.get("recorder", {})
    recorder = TrajectoryRecorder(
        save_dir=str(save_root),
        metadata={
            "script": "pi_study.py",
            "study_mode": "policy",
            "study_condition": "cond_policy",
            "study_ckpt_blind": bool(ckpt_blind),
            "study_ckpt": ckpt["id"],
            "study_ckpt_label": ckpt["label"],
            "study_ckpt_cond": ckpt["cond"],
            "study_ckpt_dir": ckpt["dir_name"],
            "study_ckpt_path": str(ckpt["path"]) if ckpt["path"] is not None else None,
            "policy_host": policy_host,
            "policy_port": int(policy_port),
            "policy_name": policy_info.get("name"),
            "policy_config": policy_info.get("config"),
            "policy_checkpoint": policy_info.get("checkpoint"),
            "policy_checkpoint_local": policy_info.get("checkpoint_local"),
            "control_hz": float(pic.get("control_hz", 15.0)),
            "open_loop_horizon": open_loop_horizon,
            "max_joint_delta": max_joint_delta,
            "gripper_enabled": bool(gc.get("enabled", False)),
            **extrinsics_metadata,
        },
        cameras=cameras if record_cameras else {},
        svo_compression=str(recorder_cfg.get("svo_compression", "H264")),
        camera_format=camera_format,
    )
    # Images on the recorder's own 15 Hz thread, stamped at capture time: the
    # control loop stalls through every inference and recorded 8-13 Hz itself.
    if record_cameras:
        recorder.set_image_sources({
            role: cameras.get(name)
            for role, name in (("exterior", exterior_name), ("wrist", wrist_name))
        })

    gripper = None
    gripper_state_cache = None
    if gc.get("enabled", False):
        from clear_franka.gripper_state import connect_robotiq_gripper

        gripper, gripper_state_cache = connect_robotiq_gripper(
            gc.host, int(gc.port), max_width_m=float(gc.get("max_width_m", 0.085)),
        )
        instrument_gripper(gripper, float(gc.get("max_width_m", 0.085)))

    print(f"\nMODE=policy study ready (no human takeover).")
    print(f'  Instruction (fixed): "{prompt}"')
    print(f"  Episodes → {save_root}")
    if ckpt_blind:
        print(
            f"  CKPT=all: each episode secretly uses one of "
            f"{_study_ckpt_all_label()} (balanced hot-swap)."
        )
    # print(
    #     "  Flow: auto-home → short-press B = ep_start → long B / f = ep_stop → "
    #     "auto-home → short B for next."
    # )
    if log_outcome:
        print("  LOG=outcome: success/fail/delete prompt after each episode.")
    print("  Flow: home → episode starts automatically. Type f to end an episode.")
    print(
        f"  Press Ctrl-C within {episode_timeout_s:g}s to stop and label. "
        "Otherwise the episode ends as a failure."
    )

    loop_rate = LoopRatePrinter()
    episode_index = 0

    with contextlib.ExitStack() as stack:
        if quest_rec is not None:
            stack.callback(quest_rec.close)
        stack.callback(terminal_m.close)
        stack.callback(operator.close)
        for camera in cameras.values():
            stack.enter_context(camera)
        if gripper is not None:
            stack.enter_context(gripper)
        if gripper_state_cache is not None:
            stack.enter_context(gripper_state_cache)
        stack.enter_context(recorder)
        stack.callback(loop_rate.newline)
        if show_feed:
            stack.callback(cv2.destroyAllWindows)

        if bridge is not None:
            bridge.set_authority("resetting")
            _stop_stroop_session(bridge)
            bridge.set_status_note("homing")
        # print("  Homing at session start…", flush=True)
        _home_policy_reset(
            robot,
            reset_joint_config,
            gripper=gripper,
            gripper_meta=gc,
            max_width_m=float(gc.get("max_width_m", 0.085)),
        )
        if bridge is not None:
            bridge.set_authority("idle")
            _stop_stroop_session(bridge)

        try:
            while True:
                if not _wait_for_policy_episode_start(
                    operator,
                    terminal_m,
                    bridge,
                    robot,
                    reset_joint_config,
                    episode_index=episode_index,
                ):
                    break

                episode_index += 1

                # Blind balanced pick + hot-swap if the served weights differ.
                if ckpt_blind and ckpt_chooser is not None:
                    picked = ckpt_chooser.next()
                    ckpt = resolve_study_ckpt(picked)
                    policy_port = _STUDY_CKPT_SWAP_PORT
                    if active_blind_ckpt != picked:
                        _hot_swap_study_ckpt(picked, port=policy_port)
                        policy_client = websocket_client_policy.WebsocketClientPolicy(
                            policy_host, policy_port)
                        active_blind_ckpt = picked
                    policy_info = _policy_info_for(
                        ckpt, policy_client, port=policy_port)

                robot.recover_from_errors()
                robot.join_motion(2)

                if bridge is not None:
                    bridge.set_ghosts_enabled(False)
                    bridge.set_authority("idle")
                    _stop_stroop_session(bridge)
                    bridge.set_status_note(f"ep number: {episode_index}")

                release = getattr(base_operator, "release_authority", None)
                if callable(release):
                    release()
                operator.poll()

                recorder.set_metadata(
                    prompt=prompt,
                    study_mode="policy",
                    study_episode=episode_index,
                    study_ckpt_blind=bool(ckpt_blind),
                    study_ckpt=ckpt["id"],
                    study_ckpt_label=ckpt["label"],
                    study_ckpt_cond=ckpt["cond"],
                    study_ckpt_dir=ckpt["dir_name"],
                    study_ckpt_path=(
                        str(ckpt["path"]) if ckpt["path"] is not None else None
                    ),
                    policy_host=policy_host,
                    policy_port=int(policy_port),
                    policy_name=policy_info.get("name"),
                    policy_config=policy_info.get("config"),
                    policy_checkpoint=policy_info.get("checkpoint"),
                    policy_checkpoint_local=policy_info.get("checkpoint_local"),
                )
                recorder.start()
                tape_begin_episode(
                    q_home=reset_joint_config,
                    gripper_open=bool(gc.get("initial_open", True)),
                    joint_stiffness=pic.joint_stiffness,
                    tracker_period_s=float(pic.get("period", 0.001)),
                    gc=gc,
                    cameras=cameras,
                    source="pi_study",
                    prompt=prompt,
                )
                if enter_gate_enabled():
                    if terminal_m is not None:
                        terminal_m.pause()
                    start_enter_stop_watch(
                        "  Press Enter to stop recording and exit."
                    )
                ep_dir = getattr(recorder, "_episode_dir", None)
                _quest_rec_set_episode(quest_rec, Path(ep_dir) if ep_dir else None)
                if bridge is not None:
                    begin_episode_running(
                        bridge,
                        Path(ep_dir) if ep_dir else recorder.path,
                        study_mode="policy",
                        episode_index=episode_index,
                        prompt=prompt,
                    )
                picoll._buzz(operator, bridge, 1)
                ep_repro_runtime = {
                    **repro_runtime,
                    "study_episode": episode_index,
                    "study_ckpt": ckpt["id"],
                    "study_ckpt_label": ckpt["label"],
                    "study_ckpt_cond": ckpt["cond"],
                    "study_ckpt_dir": ckpt["dir_name"],
                    "study_ckpt_path": (
                        str(ckpt["path"]) if ckpt["path"] is not None else None
                    ),
                    "study_ckpt_blind": bool(ckpt_blind),
                    "policy_port": int(policy_port),
                }
                with contextlib.suppress(Exception):
                    write_episode_repro(
                        episode_path=recorder.path,
                        instruction=prompt,
                        cfg=cfg,
                        cameras=cameras,
                        exterior_name=exterior_name,
                        wrist_name=wrist_name,
                        policy_depth_mode=policy_depth_mode,
                        policy_info=policy_info,
                        runtime=ep_repro_runtime,
                    )
                if bridge is not None:
                    bridge.set_task_prompt(prompt)
                    bridge.set_authority("policy")
                    bridge.set_ghosts_enabled(_AR_GHOSTS_ENABLED)
                    # Blind: never put the ckpt id on the Quest HUD.
                    bridge.set_status_note(f"ep number: {episode_index}")

                session = instrument_tracker_session(robot.start_joint_impedance_tracker(
                    period=float(pic.get("period", 0.001)),
                    stiffness=pic.joint_stiffness,
                    damping=pic.joint_damping,
                    cartesian_stiffness=pic.cartesian_stiffness,
                    cartesian_damping=pic.cartesian_damping,
                    lower_joint_limits=DEFAULT_LOWER_JOINT_LIMITS,
                    upper_joint_limits=DEFAULT_UPPER_JOINT_LIMITS,
                ))
                _ar_diag_gains(pic.joint_stiffness, pic.joint_damping)
                saved_episode_path = recorder.path
                episode_kept = True
                interrupted = False
                timed_out = False
                try:
                    episode_result = picoll._run_episode(
                        robot=robot,
                        total_eps=episode_index,
                        iteration=episode_index,
                        session=session,
                        operator=operator,
                        bridge=bridge,
                        recorder=recorder,
                        cameras=cameras,
                        policy_client=policy_client,
                        gripper=gripper,
                        gripper_state_cache=gripper_state_cache,
                        loop_rate=loop_rate,
                        prompt=prompt,
                        task_position=str(episode_index),
                        exterior_name=exterior_name,
                        wrist_name=wrist_name,
                        control_period=control_period,
                        open_loop_horizon=open_loop_horizon,
                        require_policy_hidden=bool(
                            pic.get("require_policy_hidden", True)),
                        max_joint_delta=max_joint_delta,
                        frame_stale_s=frame_stale_s,
                        gripper_stale_s=gripper_stale_s,
                        lower_limits=lower_limits,
                        upper_limits=upper_limits,
                        gc=gc,
                        show_feed=show_feed,
                        feed_jpg=feed_jpg,
                        window=window,
                        feed_state=feed_state,
                        max_duration_s=episode_timeout_s,
                    )
                    timed_out = episode_result == "timeout"
                except KeyboardInterrupt:
                    interrupted = True
                    loop_rate.newline()
                    print("\n  Episode interrupted — saving.", flush=True)
                finally:
                    with contextlib.suppress(Exception):
                        stop_tracker_motion(
                            robot, session, join_timeout=1.0, idle_timeout_s=2.0)
                    if recorder.recording:
                        if bridge is not None:
                            recorder.set_metadata(**_stroop_episode_metadata(bridge))
                        end_episode_running(
                            bridge,
                            Path(ep_dir) if ep_dir else recorder.path,
                            study_mode="policy",
                            episode_index=episode_index,
                            prompt=prompt,
                        )
                        recorder.stop()
                    tape_finish_episode()
                    if bridge is not None:
                        bridge.set_ghosts_enabled(False)
                        bridge.set_authority("idle")
                if interrupted:
                    print(f"  Episode {episode_index} saved → {save_root}")
                    terminal_m.pause()
                    try:
                        with operator.quiet():
                            prompt_outcome(saved_episode_path, prompt)
                    finally:
                        terminal_m.resume()
                    print("\n  Session stopped.")
                    break
                if timed_out:
                    print(f"  Episode {episode_index} saved → {save_root}")
                    record_timeout_failure(
                        saved_episode_path, prompt, episode_timeout_s)
                    print("\n  Session stopped.")
                    break
                picoll._buzz(operator, bridge, 2)
                print(f"  Episode {episode_index} saved → {save_root}")
                print("  Homing after ep_stop…", flush=True)
                if bridge is not None:
                    bridge.set_authority("resetting")
                    _stop_stroop_session(bridge)
                    bridge.set_status_note("homing")
                _home_policy_reset(
                    robot,
                    reset_joint_config,
                    gripper=gripper,
                    gripper_meta=gc,
                    max_width_m=float(gc.get("max_width_m", 0.085)),
                )
                if bridge is not None:
                    bridge.set_authority("idle")
                    _stop_stroop_session(bridge)
                if log_outcome:
                    terminal_m.pause()
                    try:
                        with operator.quiet():
                            prompt_outcome(saved_episode_path, prompt)
                    finally:
                        terminal_m.resume()
                    # Detect delete: mcap gone or metadata.outcome.deleted.
                    ep_path = Path(str(saved_episode_path))
                    if not ep_path.exists():
                        episode_kept = False
                    else:
                        meta_path = ep_path.parent / "metadata.json"
                        try:
                            meta = json.loads(meta_path.read_text())
                            if (meta.get("outcome") or {}).get("deleted"):
                                episode_kept = False
                        except (OSError, ValueError):
                            pass

                if ckpt_blind and ckpt_chooser is not None and ckpt["id"] is not None:
                    if episode_kept:
                        ckpt_chooser.record(int(ckpt["id"]))
                    # No live balance print — would leak counts before the next ep.
                if enter_gate_enabled():
                    break
        except KeyboardInterrupt:
            print("\n  Session stopped.")


def _nonex_append_play_order(session: Path, label: str) -> None:
    """Append one cond1 label to the session play-order list."""
    if not os.environ.get("NONEX_STUDY_DIR", "").strip():
        return
    path = Path(session) / "play_order.json"
    labels: list[str] = []
    if path.is_file():
        try:
            loaded = json.loads(path.read_text())
            if isinstance(loaded, list):
                labels = [str(x) for x in loaded]
        except (OSError, ValueError):
            labels = []
    labels.append(label)
    path.write_text(json.dumps(labels, indent=2) + "\n")
    txt = Path(session) / "play_order.txt"
    txt.write_text("\n".join(f"{i}. {lab}" for i, lab in enumerate(labels, start=1)) + "\n")


def _nonex_write_cond1_report(episode_dir, *, episode_index: int, bridge=None) -> None:
    """Cond1 report: episode length and how many Stroop tasks were answered."""
    if not os.environ.get("NONEX_STUDY_DIR", "").strip():
        return
    folder = Path(episode_dir)
    if folder.is_file():
        folder = folder.parent
    length_s = None
    meta_path = folder / "metadata.json"
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text())
            raw = meta.get("duration_s")
            if raw is not None:
                length_s = round(float(raw), 3)
        except (OSError, ValueError, TypeError):
            length_s = None
    sec = _stroop_episode_metadata(bridge) if bridge is not None else {}
    answered = int(sec.get("stroop_answered", 0) or 0)
    shown = len(sec.get("stroop_trials") or [])
    report_dir = folder / "report"
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "report.json").write_text(json.dumps({
        "condition": 1,
        "episode_index": int(episode_index),
        "label": os.environ.get("NONEX_EPISODE_PREFIX", "teleop").strip() or "teleop",
        "episode_length_s": length_s,
        "sec_tasks_done": answered,
        "sec_tasks_shown": shown,
    }, indent=2) + "\n")


def run_inference(
    cfg: ConfigDict, *, mode: int, prompt: str, path_name: str | None = None,
    disc_override: bool | None = None, log_outcome: bool = False,
):
    from zero_franky import Robot
    from franky import JointMotion, JointState, JointStopMotion

    from scipy.spatial.transform import Rotation as SciRotation
    from zero_franky.tracker_policies import passthrough_joint

    from clear_franka.diff_ik import DiffIKSolver

    if mode not in (1, 2, 3):
        raise ValueError(f"run_inference mode must be 1, 2, or 3, got {mode!r}")
    study_mode = int(mode)
    prompt = str(prompt).strip()
    if not prompt:
        raise ValueError("prompt must be non-empty")

    tc = cfg.teleop
    pic = cfg.pi
    # Operator takeover runs client-side differential IK into a joint impedance
    # tracker: explicit IK, so joint limits, singularity handling and the
    # resulting configurations are all predictable.
    _oc = tc.get("oculus", {})
    # False locks orientation at the takeover anchor and teleoperates position
    # only. Equivalent to rotation_axes: none, kept as its own switch because it
    # says what it does at the call site.
    takeover_diff_ik_rotation = bool(pic.get("diff_ik_rotation", True))
    # Which rotation axes the operator may drive, in the robot base frame:
    #   roll  = about +X (forward)   pitch = about +Y (left)   yaw = about +Z (up)
    # The clutch delta is masked to these before it reaches IK; everything else
    # is held at the takeover anchor. IK alone decides which joints deliver the
    # result — no joint is special-cased.
    takeover_rot_axes = str(pic.get("rotation_axes", "roll")).strip().lower()
    _valid_axes = {"roll", "pitch", "yaw", "all", "none"}
    for _a in takeover_rot_axes.replace("+", ",").split(","):
        if _a.strip() and _a.strip() not in _valid_axes:
            raise ValueError(
                f"pi.rotation_axes: unknown axis {_a.strip()!r}; "
                f"use any of {sorted(_valid_axes)} (comma separated)"
            )
    # Gain from hand rotation to arm rotation. 1.0 is 1:1. Applied to the
    # masked delta, so it scales only the axes actually enabled.
    takeover_rot_scale = float(pic.get("rotation_scale", 2.5))
    _tlm = study_takeover_limits(_oc)
    takeover_max_linear_speed = _tlm["max_linear_speed"]
    takeover_max_angular_speed = _tlm["max_angular_speed"]
    takeover_max_angular_speed_rot_dom = _tlm["max_angular_speed_rot_dom"]
    takeover_max_linear_accel = _tlm["max_linear_accel"]
    takeover_max_angular_accel = _tlm["max_angular_accel"]
    takeover_max_angular_accel_rot_dom = _tlm["max_angular_accel_rot_dom"]
    takeover_max_lead_m = _tlm["max_target_lead"]
    # Match teleop_dev: 50 Hz tick pacing and dt cap (not pi.command_period_s).
    takeover_cmd_period = 1.0 / _tlm["control_rate_hz"]
    takeover_max_command_dt_s = _tlm["max_command_dt_s"]
    takeover_hand_db_m = _tlm["hand_db_m"]
    takeover_hand_db_rad = _tlm["hand_db_rad"]
    takeover_ik_iters = int(_oc.get("ik_iters", 4))
    takeover_ik_max_dq = _tlm["ik_max_dq"]
    takeover_ik_q_smoothing = float(
        np.clip(float(_oc.get("ik_q_smoothing", 0.8)), 0.45, 0.70)
    )
    takeover_teleop_debug = _env_flag("AR_TELEOP_DEBUG", default=True)
    takeover_ik_vel_margin = _tlm["ik_velocity_margin"]
    takeover_ik_acc_margin = _tlm["ik_acceleration_margin"]
    takeover_ik_settle_m = float(_oc.get("ik_settle_pos_m", 0.004))
    takeover_ik_settle_r = float(_oc.get("ik_settle_rot_rad", 0.02))
    fine_hand_v_lo = _tlm["fine_hand_v_lo"]
    fine_hand_v_hi = _tlm["fine_hand_v_hi"]
    fine_hand_w_lo = _tlm["fine_hand_w_lo"]
    fine_hand_w_hi = _tlm["fine_hand_w_hi"]
    fine_cap_floor = _tlm["fine_cap_floor"]
    fine_scale_ema = _tlm["fine_scale_ema"]
    fine_lead_floor = _tlm["fine_lead_floor"]
    fine_ik_dq_floor = _tlm["fine_ik_dq_floor"]
    local_extent_lo_m = _tlm["local_extent_lo_m"]
    local_extent_hi_m = _tlm["local_extent_hi_m"]
    local_gain_floor = _tlm["local_gain_floor"]
    local_gain_ema = _tlm["local_gain_ema"]
    local_hist_len = _tlm["local_hist_len"]
    trans_primary_min_pos_m = _tlm["trans_primary_min_pos_m"]
    trans_primary_max_rot_deg = _tlm["trans_primary_max_rot_deg"]
    rot_dom_min_rot_deg = _tlm["rot_dom_min_rot_deg"]
    rot_dom_max_pos_m = _tlm["rot_dom_max_pos_m"]
    rot_dom_coast_rot_rad = _tlm["rot_dom_coast_rot_rad"]
    hold_still_s = _tlm["hold_still_s"]
    hold_reopen_pos_m = _tlm["hold_reopen_pos_m"]
    hold_v_max = _tlm["hold_v_max"]
    wrist_joystick_only = _tlm["wrist_joystick_only"]
    yaw_to_wrist_min_align = _tlm["yaw_to_wrist_min_align"]
    yaw_to_wrist_min_cond = _tlm["yaw_to_wrist_min_cond"]
    wrist_js_max_rate = _tlm["wrist_js_max_rate"]
    wrist_js_max_accel = _tlm["wrist_js_max_accel"]

    def _coast_or_hold(
        q_last: np.ndarray,
        prev_dq: np.ndarray | None,
        dt: float,
        *,
        velocity_margin: float | None = None,
    ) -> np.ndarray:
        """Stop commanding, without stopping in one tick (teleop_dev parity)."""
        tick = max(float(dt), 1e-4)
        rate = (
            0.0
            if prev_dq is None
            else float(np.max(np.abs(prev_dq))) / tick
        )
        if rate <= 0.01:
            return q_last.copy()
        return limit_joint_step(
            q_last,
            q_last,
            tick,
            max_step=0.0,
            velocity_margin=(
                takeover_ik_vel_margin
                if velocity_margin is None
                else velocity_margin
            ),
            prev_dq=prev_dq,
            acceleration_margin=takeover_ik_acc_margin,
        )

    reset_joint_config = np.asarray(
        cfg.pi.get("reset_joint_config", tc.reset_joint_config), dtype=float
    )
    gc = cfg.get("gripper", {})
    vc = cfg.get("visualization", {})
    pointcloud_cfg = vc.get("pointclouds", {})
    pointcloud_source = next(
        (name for name in ("third_person", "hand") if pointcloud_cfg.get(name, {}).get("enabled", False)),
        "third_person",
    )
    pc = pointcloud_cfg.get(pointcloud_source, {})
    pointcloud_enabled = bool(vc.get("enabled", False) and pc.get("enabled", False))

    exterior_name = str(pic.get("exterior_camera", "third_person"))
    wrist_name = str(pic.get("wrist_camera", "hand"))
    control_period = 1.0 / float(pic.get("control_hz", 15.0))
    open_loop_horizon = int(pic.get("open_loop_horizon", 8))
    require_policy_hidden = bool(pic.get("require_policy_hidden", True))
    max_joint_delta = float(pic.get("max_joint_delta", 0.2))
    frame_stale_s = float(pic.get("frame_stale_s", 0.5))
    # Keep π running while the operator drives: it goes on producing chunks,
    # which are drawn on the headset and logged with their hidden states, but
    # never sent to the arm. Teleoperation is unchanged. Inference runs on a
    # worker thread (see preview_inference.py) because policy_client.infer
    # blocks for tens of ms and the control loop runs at ~64 Hz -- inline, it
    # would starve the joint stream.
    #
    # Without this the record goes dark exactly where it matters: an episode's
    # takeovers are the interesting part, and nothing said what the policy
    # believed while it was being corrected.
    preview_takeover = bool(pic.get("preview_during_takeover", True))
    # MODE=1 is pure teleop: never draw policy/preview ghost chunks in the
    # headset (no π horizon projection over the live arm).
    if study_mode == 1:
        preview_takeover = False
    # 4 Hz: the policy's own chunk spans far longer than 250 ms, so a faster
    # refresh mostly redraws the same prediction while adding server load.
    preview_hz = float(pic.get("preview_hz", 4.0))
    gripper_stale_s = float(pic.get("gripper_stale_s", 0.5))
    lower_limits = np.asarray(DEFAULT_LOWER_JOINT_LIMITS, dtype=float)
    upper_limits = np.asarray(DEFAULT_UPPER_JOINT_LIMITS, dtype=float)
    
    # Live camera UI (mimic run.sh SHOW=1): ON by default. Boot already called
    # _ensure_display() so DISPLAY defaults to :1. Always writes data/pi_feed.jpg
    # (like teleop_feed.jpg) even if the OpenCV window fails.
    _show = os.environ.get("SHOW", os.environ.get("show", "1")).strip().lower()
    show_feed = _show not in ("", "0", "false", "no")
    win = "pi study camera feed"
    nonex_dir = os.environ.get("NONEX_STUDY_DIR", "").strip()
    if nonex_dir:
        save_root = Path(nonex_dir)
    else:
        save_root = Path(study_save_dir(cfg, study_mode, path_name=path_name))
    save_root.mkdir(parents=True, exist_ok=True)
    quest_rec = _start_quest_recorder(save_root)
    study_clutch_log_path = _study_clutch_log_path(save_root)
    if study_clutch_log_path is not None:
        print(f"  [takeover] clutch logs → {study_clutch_log_path}", flush=True)
    clutch_undo = ClutchUndoManager(
        save_root / "clutch_logs",
        waypoint_interval_s=takeover_cmd_period,
        title="clutch",
    )
    print(
        f"  [clutch-undo] logs → {clutch_undo.original_log_path().name} + "
        f"{clutch_undo.stripped_log_path().name} (per episode after long-press B)",
        flush=True,
    )
    quest_rec = _start_quest_recorder(save_root)
    study_clutch_log_path = _study_clutch_log_path(save_root)
    if study_clutch_log_path is not None:
        print(f"  [takeover] clutch logs → {study_clutch_log_path}", flush=True)
    clutch_undo = ClutchUndoManager(
        save_root / "clutch_logs",
        waypoint_interval_s=takeover_cmd_period,
        title="clutch",
    )
    print(
        f"  [clutch-undo] logs → {clutch_undo.original_log_path().name} + "
        f"{clutch_undo.stripped_log_path().name} (per episode after long-press B)",
        flush=True,
    )
    study_clutch_log_path = _study_clutch_log_path(save_root)
    if study_clutch_log_path is not None:
        print(f"  [takeover] clutch logs → {study_clutch_log_path}", flush=True)
    clutch_undo = ClutchUndoManager(
        save_root / "clutch_logs",
        waypoint_interval_s=takeover_cmd_period,
    )
    feed_jpg = save_root / "pi_study_feed.jpg"
    feed_imshow_warned = False
    if show_feed:
        print(
            f"  camera feed ON → window '{win}' + {feed_jpg} "
            f"(SHOW=0 to disable; DISPLAY={os.environ.get('DISPLAY')} "
            f"XAUTHORITY={os.environ.get('XAUTHORITY', 'none')})"
        )
    else:
        print("  camera feed OFF (SHOW=0)")

    # Fixed for the whole study session (CLI PROMPT=...).
    prompt = prompt

    # Which device drives the takeover:
    #   ar  — ARAttempt over TCP; room-fixed axes via quest_to_robot_matrix when
    #         the app sends controller/head poses or quest_world deltas.
    #   adb — Teleop APK through oculus_controller (same room-fixed mapping).
    operator_pref = str(
        os.environ.get("PI_OPERATOR", pic.get("operator", "ar"))
    ).strip().lower()
    if operator_pref not in ("ar", "adb"):
        raise ValueError(f"pi.operator must be 'ar' or 'adb', got {operator_pref!r}")

    # ARAttempt must stream clutch deltas for physical teleop (direct).
    # "ghost" is visual-only and stays buttons-only by design on Quest.
    # Force direct — do not inherit a shell AR_ADJUST_MODE=ghost.
    os.environ["AR_ADJUST_MODE"] = "direct"
    # Force — a stale LIVE_INTERVENTION=0 in the shell leaves samples buttons-only.
    os.environ["LIVE_INTERVENTION"] = "1"
    # Opt-in: let the operator re-place the projected arm before the policy
    # runs, approving with A. Off by default, so an un-flagged run comes up
    # locked at the saved pose exactly as before.
    _place_adjust = str(
        os.environ.get(
            "AR_PLACE_ADJUST",
            os.environ.get("RECALIBRATE", pic.get("place_adjust", "0")),
        )
    ).strip().lower() not in ("", "0", "false", "no", "off")
    os.environ.setdefault("AR_IGNORE_COMMAND_BUTTONS", "1")
    # Study default: secondary-task Stroop on unless the operator sets SEC=0.
    os.environ.setdefault("SEC", "1")
    # Mesh off before bridge construct so the first TCP frames match MODE=1/2/3,
    # unless RECALIBRATE=1 (mesh must stay visible until placement is approved).
    if study_mode in (1, 2, 3) and not _place_adjust:
        os.environ["AR_ARM_MESH"] = "0"
        os.environ["AR_GHOSTS"] = "0"
    elif _place_adjust:
        os.environ["AR_ARM_MESH"] = "1"
        os.environ["AR_GHOSTS"] = "0"
    # LIVE_INTERVENTION already forced above — app gates pose streaming on it.
    _ar_dir = str(Path(__file__).resolve().parent / "ar_viz")
    if _ar_dir not in sys.path:
        sys.path.insert(0, _ar_dir)
    if operator_pref == "ar":
        try:
            from quest_launch import launch_arattempt
        except ImportError:
            from ar_viz.quest_launch import launch_arattempt  # type: ignore
        launch_arattempt()
        print(f"  [ar_viz] AR_ADJUST_MODE={os.environ['AR_ADJUST_MODE']} (need direct for arm teleop)")

    _AR_BRIDGE = None
    try:
        if operator_pref != "ar":
            raise RuntimeError("pi.operator=adb — Teleop APK owns the headset")
        from ar_viz_bridge import ARVizBridge
        _AR_BRIDGE = ARVizBridge()
        if (os.environ.get("AR_CAL_DUMP") or "").strip() not in ("", "0"):
            # Wire tap for calibration: the bridge silently drops unknown
            # message types, so print EVERYTHING the app sends — unknown types
            # in full, and gripped oculus samples verbatim (throttled).
            import json as _json
            _known = {"ar_lock", "lock", "locked", "ar_pause", "pause", "ar_resume",
                      "resume", "ar_abort", "abort", "ping"}
            _orig_inbound = _AR_BRIDGE._handle_inbound
            _last_dump = [0.0]

            def _tapped_inbound(raw):
                try:
                    data = _json.loads((raw or "").strip())
                    typ = str(data.get("type", "?")).lower()
                    if typ not in _known:
                        now_t = time.monotonic()
                        gripped = bool(data.get("grip"))
                        if typ not in ("ar_oculus_sample", "oculus_sample"):
                            print(f"[ar-cal] UNKNOWN type={typ}: {raw[:300]}", flush=True)
                        elif gripped and now_t - _last_dump[0] >= 0.5:
                            _last_dump[0] = now_t
                            print(f"[ar-cal] sample: {raw[:400]}", flush=True)
                except Exception:
                    pass
                return _orig_inbound(raw)

            _AR_BRIDGE._handle_inbound = _tapped_inbound
            print("[ar-cal] wire tap active — gripped samples and unknown "
                  "message types print verbatim", flush=True)
        _AR_BRIDGE.set_policy_action_space("joint_position")
        _AR_BRIDGE.set_ghosts_enabled(False)
        # Modes 1/2/3: mesh stays off for the study — but NOT during RECALIBRATE.
        # place_adjust turns mesh on until A approves; hide afterward.
        if study_mode in (1, 2, 3):
            os.environ["AR_ARM_MESH"] = "0"
            os.environ["AR_GHOSTS"] = "0"
            global _AR_GHOSTS_ENABLED
            _AR_GHOSTS_ENABLED = False
            if not _place_adjust:
                if hasattr(_AR_BRIDGE, "set_arm_mesh_enabled"):
                    _AR_BRIDGE.set_arm_mesh_enabled(False)
                elif hasattr(_AR_BRIDGE, "hide_live_mesh"):
                    with contextlib.suppress(Exception):
                        _AR_BRIDGE.hide_live_mesh()
        _AR_BRIDGE.set_authority("idle")
        # Ignore inbound lock updates unless the operator is actively
        # recalibrating and saving a new pose. Default is already False on the
        # bridge; set explicitly so reconnect cannot rewrite the global pose.
        _AR_BRIDGE.allow_room_relock = bool(_place_adjust)
        if _place_adjust:
            print("  [ar] room lock OPEN — a new calibration will be saved.", flush=True)
            print("  [ar] arm mesh ON until placement is approved (A).", flush=True)
        else:
            print("  [ar] room lock LOCKED in global/tracking space (saved pose).", flush=True)
        # Must be set BEFORE the headset connects: the app reads place_adjust
        # off ar_hello and honours it once per TCP connection, so advertising
        # it later means the operator never gets the prompt.
        _AR_BRIDGE.set_place_adjust(_place_adjust)
        _AR_BRIDGE.set_task_prompt(prompt)
        _AR_BRIDGE.set_status_note("ep number: 0 · short-press B to start")
        # Alarm stays off until a discriminator flag. Leaving it on from hello
        # means the headset never hears a rising edge when the flag actually fires.
        _AR_BRIDGE.set_attention_cue(False)
        if hasattr(_AR_BRIDGE, "set_study_mode"):
            _AR_BRIDGE.set_study_mode(study_mode)
        # Stroop OFF until ep_start (short B). SEC=0 keeps it off.
        if hasattr(_AR_BRIDGE, "set_stroop_session"):
            try:
                _AR_BRIDGE.set_stroop_session(False, force=True)
            except TypeError:
                _AR_BRIDGE.set_stroop_session(False)
    except Exception as _ar_exc:
        print(f"[ar_viz] not started ({_ar_exc}); running without AR")
        _AR_BRIDGE = None

    robot = Robot(cfg.robot.ip)
    robot.recover_from_errors()
    with contextlib.suppress(Exception):
        robot.start_state_stream()

    # Blocks only when placement adjust was asked for. Robot joints must already
    # be streaming so the projected mesh is drawable while aligning.
    if _AR_BRIDGE is not None and _place_adjust:
        q = None
        try:
            from record_replay_path import _measured_q
            time.sleep(0.2)
            q = _measured_q(robot)
        except Exception:
            q = None
        if q is None:
            with contextlib.suppress(Exception):
                state = robot.state_d
                q = np.asarray(getattr(state, "q", None), dtype=float).reshape(-1)
        if q is None or len(q) < 7:
            q = np.asarray(
                cfg.pi.get("reset_joint_config", cfg.teleop.reset_joint_config),
                dtype=float,
            ).reshape(-1)
        if hasattr(_AR_BRIDGE, "seed_live_joints"):
            _AR_BRIDGE.seed_live_joints(q[:7])
        if hasattr(_AR_BRIDGE, "set_live_probe"):
            def _probe(_robot=robot, _fallback=q[:7]):
                try:
                    from record_replay_path import _measured_q
                    m = _measured_q(_robot)
                    if m is not None and len(m) >= 7:
                        return np.asarray(m[:7], dtype=float)
                except Exception:
                    pass
                return np.asarray(_fallback, dtype=float)
            _AR_BRIDGE.set_live_probe(_probe)
        print("  [ar] streaming live joints for placement — approve with A.", flush=True)
        result = _AR_BRIDGE.wait_for_place_adjust()
        print(f"  [ar_viz] place_adjust → {result}", flush=True)
        _AR_BRIDGE.set_place_adjust(False)
        _AR_BRIDGE.allow_room_relock = False
        if hasattr(_AR_BRIDGE, "_push_room_lock_now"):
            with contextlib.suppress(Exception):
                _AR_BRIDGE._push_room_lock_now()
        if study_mode in (1, 2, 3):
            if hasattr(_AR_BRIDGE, "set_arm_mesh_enabled"):
                _AR_BRIDGE.set_arm_mesh_enabled(False)
            elif hasattr(_AR_BRIDGE, "hide_live_mesh"):
                with contextlib.suppress(Exception):
                    _AR_BRIDGE.hide_live_mesh()
            print("  [ar] arm mesh OFF after placement approve; room lock frozen.", flush=True)

    # Stay in ARAttempt for the whole episode (no Teleop APK / am start mid-run).
    operator = make_study_teleop_operator(
        cfg, _AR_BRIDGE, study_mode=study_mode,
    )
    operator.start()

    # All robot study modes (1/2/3/policy) always record rgb. MODE=sec_base is
    # the only arm without cameras / MP4. Config pi.record is ignored here so a
    # joints override cannot silently drop video needed for fine-tuning.
    configured_record = str(pic.get("record", "rgb"))
    record_mode = "rgb"
    if configured_record != "rgb":
        print(
            f"  [study] forcing pi.record=rgb (config had {configured_record!r})",
            flush=True,
        )
    record_cameras = True
    camera_format = "rgb"

    from clear_franka.camera import enabled_camera_names, get_camera_config, make_zed_camera

    # Depth runs inside grab(), so leaving NEURAL on for two cameras starves the
    # color stream the policy actually consumes. Only the point cloud needs it.
    policy_depth_mode = str(pic.get("depth_mode", "NONE"))

    cameras = {}
    pointcloud_camera = None
    if not _env_flag("CAMERAS", default=True):
        record_cameras = False
        pointcloud_enabled = False
        print(
            "  [camera] CAMERAS=0 — skipping ZED; recording joints only.",
            flush=True,
        )
    else:
        camera_names = enabled_camera_names(cfg, include=(exterior_name, wrist_name))
        missing_serial = [
            name for name in camera_names
            if len(camera_names) > 1 and get_camera_config(cfg, name)["serial_number"] is None
        ]
        if missing_serial:
            raise ValueError(
                "Multiple ZED cameras are enabled; set camera.cameras.<name>.serial_number for "
                + ", ".join(missing_serial)
            )
        try:
            for name in camera_names:
                depth_override = None if (pointcloud_enabled and name == pointcloud_source) else policy_depth_mode
                cameras[name] = make_zed_camera(cfg, name, depth_mode=depth_override)
                cameras[name].run()
            for name in (exterior_name, wrist_name):
                if name not in cameras:
                    raise ValueError(
                        f"Policy camera {name!r} is not among the enabled cameras: "
                        f"{sorted(cameras)}"
                    )
                cameras[name].start_rgb_stream()
            pointcloud_camera = cameras.get(pointcloud_source)
            print(f"  ZED cameras ready: {', '.join(cameras)}.")
            print("  Recording: rgb (MP4 per camera + JPEG frames in mcap).", flush=True)
        except Exception as exc:
            print(f"  [camera] Failed to initialize: {exc}")
            for cam in cameras.values():
                try:
                    cam.close()
                except Exception:
                    pass
            cameras = {}
            pointcloud_camera = None
            pointcloud_enabled = False
            print(
                "  [camera] study modes require both ZED cameras for pi.record=rgb; "
                "refusing to record blind.\n"
                "    Fix CUDA/GPU and ZED drivers, or pass CAMERAS=0 to run "
                "without cameras. (MODE=sec_base is the only arm without cameras.)",
                flush=True,
            )
            raise SystemExit(2) from exc

    # MODE=1 is full teleop. Do not block on the π server — that wait happens
    # before the B-hold loop, so a missing policy looks like "long-press does nothing".
    if study_mode == 1:
        policy_client = None
        print("  MODE=1: no policy server (teleop only).")
    else:
        policy_client = websocket_client_policy.WebsocketClientPolicy(
            str(pic.get("host", "0.0.0.0")), int(pic.get("port", 8000))
        )
        print(f"  Policy server: {pic.get('host')}:{pic.get('port')}")

    model_cfg = pic.get("model") or {}
    if not isinstance(model_cfg, dict):
        model_cfg = dict(model_cfg) if model_cfg else {}
    checkpoint_local = model_cfg.get("checkpoint_local")
    if policy_client is None:
        server_metadata = {"skipped": "MODE=1 teleop only"}
    else:
        try:
            server_metadata = repro_log.json_safe(policy_client.get_server_metadata())
        except Exception as exc:
            server_metadata = {"error": str(exc)}
    # ACTION=jointpos (MODE=2 only): the policy emits absolute joint targets.
    absolute_joints = (
        policy_client is not None and os.environ.get("ACTION") == "jointpos")
    policy_info = {
        "framework": "openpi",
        "name": model_cfg.get("name"),
        "config": model_cfg.get("config"),
        "checkpoint": model_cfg.get("checkpoint"),
        "checkpoint_local": checkpoint_local,
        "checkpoint_local_sha256": repro_log.file_sha256(checkpoint_local),
        "host": str(pic.get("host", "0.0.0.0")),
        "port": int(pic.get("port", 8000)),
        "action_space": (
            "absolute_joint_position" if absolute_joints else "joint_velocity"),
        "server_metadata": server_metadata,
    }
    if absolute_joints:
        # Same labels as MODE=policy: the server cannot say which checkpoint it
        # runs, so this names the released joint-position one.
        policy_info.update(
            name="pi05_droid_jointpos",
            config="pi05_droid_jointpos",
            checkpoint="gs://openpi-assets/checkpoints/pi05_droid_jointpos",
            checkpoint_local=None,
            checkpoint_local_sha256=None,
        )
        print("  [action] absolute joint targets (joint-position model)", flush=True)
    print(
        f"  Policy model: {policy_info.get('name') or '(unset)'} "
        f"config={policy_info.get('config') or '(unset)'} "
        f"checkpoint={policy_info.get('checkpoint') or '(unset)'}"
    )

    repro_runtime = {
        "control_hz": float(pic.get("control_hz", 15.0)),
        "open_loop_horizon": open_loop_horizon,
        "max_joint_delta": max_joint_delta,
        "frame_stale_s": frame_stale_s,
        "gripper_stale_s": gripper_stale_s,
        "depth_mode": policy_depth_mode,
        "record_mode": record_mode,
        "camera_format": camera_format,
        "policy_image_size": POLICY_IMAGE_SIZE,
        "exterior_zoom": _exterior_zoom(),
        "joint_stiffness": list(pic.get("joint_stiffness", [])),
        "joint_damping": list(pic.get("joint_damping", [])),
        "cartesian_stiffness": list(pic.get("cartesian_stiffness", [])),
        "cartesian_damping": list(pic.get("cartesian_damping", [])),
        "reset_joint_config": reset_joint_config.tolist(),
        "period": float(pic.get("period", 0.001)),
        "exterior_camera": exterior_name,
        "wrist_camera": wrist_name,
        "svo_compression": str(cfg.get("recorder", {}).get("svo_compression", "H264")),
    }

    extrinsics_metadata = {}
    for cam_name in cameras:
        cam_cfg = cfg.get("cameras", {}).get(cam_name, {})
        ext_path = cam_cfg.get("extrinsics_path")
        try:
            with open(ext_path) as f:
                extrinsics_metadata[f"extrinsics_{cam_name}"] = f.read()
        except OSError:
            print(f"  [recorder] No extrinsics found for {cam_name} at {ext_path}; not embedded in episode.")

    recorder_cfg = cfg.get("recorder", {})
    recorder = TrajectoryRecorder(
        save_dir=str(save_root),
        metadata={
            "script": "pi_study.py",
            "study_mode": study_mode,
            "study_condition": f"cond{study_mode}",
            "policy_host": str(pic.get("host", "0.0.0.0")),
            "policy_port": int(pic.get("port", 8000)),
            "policy_name": policy_info.get("name"),
            "policy_config": policy_info.get("config"),
            "policy_checkpoint": policy_info.get("checkpoint"),
            "control_hz": float(pic.get("control_hz", 15.0)),
            "open_loop_horizon": open_loop_horizon,
            "max_joint_delta": max_joint_delta,
            "gripper_enabled": bool(gc.get("enabled", False)),
            **extrinsics_metadata,
        },
        cameras=cameras if record_cameras else {},
        svo_compression=str(recorder_cfg.get("svo_compression", "H264")),
        camera_format=camera_format,
    )
    # Images on the recorder's own 15 Hz thread, stamped at capture time: the
    # control loop stalls through every inference and recorded 8-13 Hz itself.
    if record_cameras:
        recorder.set_image_sources({
            role: cameras.get(name)
            for role, name in (("exterior", exterior_name), ("wrist", wrist_name))
        })

    gripper = None
    gripper_state_cache = None
    if gc.get("enabled", False):
        try:
            from clear_franka.gripper_state import connect_robotiq_gripper

            gripper, gripper_state_cache = connect_robotiq_gripper(
                gc.host, int(gc.port), max_width_m=float(gc.get("max_width_m", 0.085)),
            )
            instrument_gripper(gripper, float(gc.get("max_width_m", 0.085)))
        except Exception as e:
            print(f"  [gripper] Failed to initialize: {e}")
            raise

    visualizer = None
    pointcloud_frame_name = None
    if vc.get("enabled", False):
        from clear_franka.visualization import CortadoViserVisualizer

        visualizer = CortadoViserVisualizer(
            host=vc.get("host", "0.0.0.0"),
            port=int(vc.get("port", 8080)),
        )
        if pointcloud_enabled and pointcloud_camera is not None:
            frame_name = pc.get(
                "frame_name",
                "hand_zed" if pointcloud_source == "hand" else "/third_person_zed",
            )
            if pointcloud_source == "hand":
                pointcloud_frame_name = visualizer.add_hand_camera_frame_from_extrinsics(
                    frame_name,
                    cfg.cameras.hand.get("extrinsics_path"),
                )
            else:
                pointcloud_frame_name = visualizer.add_camera_frame_from_extrinsics(
                    frame_name,
                    cfg.cameras.third_person.get("extrinsics_path"),
                )
            pointcloud_camera.start_pointcloud_stream(
                update_hz=float(pc.get("update_hz", 5.0)),
                stride=int(pc.get("stride", 4)),
                max_points=int(pc.get("max_points", 100_000)),
                max_distance_m=float(pc.get("max_distance_m", 3.0)),
            )
            print(f"  [viser] {pointcloud_source} ZED point cloud enabled.")

    print(f"{operator.name} study rollout ready (MODE={study_mode}).")
    print(f'  Instruction (fixed): "{prompt}"')
    print(f"  Episodes → {save_root}/<YYYYMMDD_HHMMSS>")
    print("  Enter saves the episode and homes. Type t to record the next.")
    # print(
    #     "  Flow: auto-home → short-press B = ep_start → long-press B / type f = "
    #     "ep_stop → auto-home → short B for next."
    # )
    if _sec_armed():
        print("  Stroop ON only during the episode (ep_start…ep_stop).")
    if study_mode == 1:
        # print("  MODE=1: full teleop after ep_start. No ghost chunks.")
        print("  Hold A unlocks a locked arm. Grip+trigger does not unlock.")
    elif study_mode == 2:
        # print("  MODE=2: policy after ep_start; tap B intervene; long B / f = ep_stop.")
        print("  Hold A unlocks a locked arm (not revert). Grip+trigger does not unlock.")
        print("  No idle teleop between episodes.")
    else:
        # print("  MODE=3: like MODE=2, but type 'm' *or* the live discriminator to intervene (not tap B).")
        # print("  Tap B hands control back to the policy; long-press B / type f = ep_stop.")
        print("  Hold A unlocks a locked arm (not revert). Grip+trigger does not unlock.")
    for instruction in operator.instructions:
        print(f"  {instruction}")
    if gripper is None:
        print("  Gripper control is disabled.")
    print("  Press Ctrl-C to stop.")
    # print(
    #     f"  Logs: STUDY_TELEOP_LOG={'on' if _env_flag('STUDY_TELEOP_LOG', default=True) else 'off'} "
    #     f"AR_TELEOP_DEBUG={'on' if takeover_teleop_debug else 'off'} "
    #     f"(set =0 to quiet).",
    #     flush=True,
    # )

    loop_rate = LoopRatePrinter()
    human_control = False
    # Episodes completed or in progress in this process (1 after first start).
    episode_index = 0
    session_started = False
    terminal_m = TerminalMWatcher()
    terminal_m.start()
    if study_mode == 3:
        # print(
        #     "  [terminal] type f = ep_stop (long B); type m = intervene.",
        #     flush=True,
        # )
        pass
    else:
        # print(
        #     "  [terminal] type f = ep_stop while recording; short B starts at home.",
        #     flush=True,
        # )
        pass

    last_state_abs: float | None = None
    last_state_change_t: float | None = None
    freeze_reported = False
    missing_state_fields_warned: set[str] = set()
    # Per-tick record of commanded vs measured joint rate, kept only long enough
    # to explain a reflex trip. libfranka reports joint_velocity_violation when
    # the motion is JOINED, by which point the offending tick is long gone and
    # the message names neither the joint nor the rate, so without this the only
    # evidence is "something, somewhere, went too fast".
    dq_trace: list[tuple[float, np.ndarray, np.ndarray]] = []

    # MODE=3 live discriminator: same takeover signal as typing ``m``.
    disc_cfg = dict(pic.get("discriminator") or {})
    disc_enabled = bool(disc_cfg.get("enabled", True))
    if disc_override is not None:
        disc_enabled = bool(disc_override)
    disc_trigger = None
    if study_mode == 3 and disc_enabled:
        from intervention_franka.Inference.live import LiveInterventionTrigger

        _disc_log = None
        # Default ON: print every score. STUDY_DISC_LOG=0 or
        # pi.discriminator.verbose=false quietens to heartbeat/fire only.
        _disc_verbose = bool(disc_cfg.get("verbose", True))
        if "STUDY_DISC_LOG" in os.environ:
            _disc_verbose = _env_flag("STUDY_DISC_LOG", default=True)
        if bool(disc_cfg.get("log", True)) or _disc_verbose:
            def _disc_log(msg: str) -> None:
                loop_rate.newline()
                print(msg, flush=True)

        _model = disc_cfg.get("model")
        disc_trigger = LiveInterventionTrigger(
            None if _model in (None, "", "null") else _model,
            gripper_motion_threshold_m_s=float(
                disc_cfg.get("gripper_motion_threshold_m_s", 0.01)
            ),
            gripper_active_hold_s=float(
                disc_cfg.get("gripper_active_hold_s", 3.0)
            ),
            log=_disc_log,
            verbose=_disc_verbose,
        )
        print(
            f"  [mode3] live discriminator armed → {disc_trigger.path.name} "
            f"(threshold family={disc_trigger.disc.threshold_family}, "
            f"verbose={'on' if _disc_verbose else 'off'}). "
            "Fires the same takeover as typing m.",
            flush=True,
        )
    elif study_mode == 3:
        print(
            "  [mode3] live discriminator OFF (DISC=0 or pi.discriminator.enabled=false); "
            "terminal m only.",
            flush=True,
        )

    def buzz_recording(started: bool) -> None:
        """One buzz = recording started; two = stopped (same as teleop_dev.py)."""
        pattern = getattr(operator, "pulse_haptic_pattern", None)
        if callable(pattern):
            pattern(1 if started else 2)
        elif _AR_BRIDGE is not None:
            _AR_BRIDGE.send_haptic(1 if started else 2)

    def buzz_takeover(entering_human: bool) -> None:
        pulse = getattr(operator, "pulse_haptic", None)
        if callable(pulse):
            pulse()
        elif _AR_BRIDGE is not None:
            _AR_BRIDGE.send_haptic(1)

    def alarm_discriminator() -> None:
        """Headset alarm + red frame when the live discriminator flags.

        Keep AR takeover OPEN so Quest streams clutch deltas while the arm is
        held. Closing intervention here made every gripped sample buttons-only.
        """
        if _AR_BRIDGE is None:
            return
        # Live arm visible through the open takeover (pose stream for teleop).
        _AR_BRIDGE.set_preview_during_takeover(True)
        _AR_BRIDGE.set_intervention_active(True)
        if hasattr(_AR_BRIDGE, "set_arm_mesh_enabled"):
            _AR_BRIDGE.set_arm_mesh_enabled(True)
        # Red frame first (authority→human), then sound on ar_state (not hello).
        _AR_BRIDGE.set_authority("human")
        fire = getattr(_AR_BRIDGE, "fire_discriminator_alarm", None)
        pulse_alarm = getattr(_AR_BRIDGE, "pulse_attention_alarm", None)
        if callable(fire):
            fire()
        elif callable(pulse_alarm):
            pulse_alarm()
        else:
            _AR_BRIDGE.set_attention_cue(False)
            _AR_BRIDGE.set_attention_cue(True)
        # Re-push authority after the attention edge.
        _AR_BRIDGE.set_authority("human")
        pub = getattr(_AR_BRIDGE, "_publish_authority_now", None)
        if callable(pub):
            with contextlib.suppress(Exception):
                pub()
        pattern = getattr(operator, "pulse_haptic_pattern", None)
        if callable(pattern):
            pattern(2)
        else:
            _AR_BRIDGE.send_haptic(2)

    # What we last COMMANDED, as opposed to what the fingers achieved.
    _grip_max_width_m = float(gc.get("max_width_m", 0.085))
    _grip_open_width_m = float(gc.get("open_width_m", 0.085))
    _grip_close_width_m = float(gc.get("close_width_m", 0.0))
    gripper_open = bool(gc.get("initial_open", True))
    measured = None
    if gripper_state_cache is not None:
        deadline = time.monotonic() + 1.5
        while time.monotonic() < deadline:
            try:
                measured, *_rest = gripper_state_cache.latest_telemetry(
                    max_width_m=_grip_max_width_m
                )
            except Exception:
                measured = None
            if measured is not None:
                break
            time.sleep(0.05)
    if measured is None and gripper is not None:
        try:
            measured = gripper.position_width(
                refresh_status=True, max_width_m=_grip_max_width_m
            )
        except Exception:
            measured = None
    if measured is not None:
        gripper_open = float(measured) > 0.5 * _grip_max_width_m
        # print(
        #     f"  [gripper] start {'open' if gripper_open else 'closed'} "
        #     f"({float(measured):.3f} m) — first trigger will toggle.",
        #     flush=True,
        # )
    gripper_closed_cmd = not gripper_open

    def _width_to_gripper_position(width_m: float) -> int:
        w = min(max(float(width_m), 0.0), _grip_max_width_m)
        return int(round((1.0 - w / _grip_max_width_m) * 255.0))

    def send_gripper_width(width_m: float) -> None:
        """Command opening width in metres (teleop_dev parity: move_width)."""
        nonlocal last_gripper_position, gripper_open, gripper_closed_cmd
        if gripper is None:
            return
        pos = _width_to_gripper_position(width_m)
        if pos == last_gripper_position:
            return
        try:
            gripper.move_width(
                width_m,
                speed=int(gc.get("speed", 255)),
                force=int(gc.get("force", 255)),
                wait=False,
                max_width_m=_grip_max_width_m,
            )
            last_gripper_position = pos
            gripper_open = width_m > (_grip_max_width_m * 0.5)
            gripper_closed_cmd = not gripper_open
        except Exception as e:
            loop_rate.newline()
            print(f"  [gripper] command failed: {e}")

    def _jaw_is_open() -> bool | None:
        """Current jaw, or None if neither cache nor RPC has a reading."""
        width = None
        if gripper_state_cache is not None:
            try:
                width, *_rest = gripper_state_cache.latest_telemetry(
                    max_width_m=_grip_max_width_m
                )
            except Exception:
                width = None
        if width is None and gripper is not None:
            try:
                width = gripper.position_width(
                    refresh_status=True, max_width_m=_grip_max_width_m
                )
            except Exception:
                width = None
        if width is None:
            return None
        return float(width) > 0.5 * _grip_max_width_m

    def toggle_gripper() -> None:
        """Index-trigger tap: open ↔ closed (same widths as teleop_dev).

        Trust the measured jaw, not the last flag. After activate the fingers
        are usually closed while the flag starts open, so the first press
        commanded close again and the jaw did not move.
        """
        nonlocal gripper_open, gripper_closed_cmd
        measured = _jaw_is_open()
        if measured is not None:
            gripper_open = measured
        if gripper_open:
            send_gripper_width(_grip_close_width_m)
            gripper_open = False
        else:
            send_gripper_width(_grip_open_width_m)
            gripper_open = True
        gripper_closed_cmd = not gripper_open

    pending_label_path = None
    reset_pending = False
    # After session/ep_stop home: wait short B, then start the episode (no re-home).
    start_pending = True
    enter_started = False
    exit_after_episode = False

    def _hud_episode_note() -> str:
        # Exactly this wording, on its own line under the control word, which
        # stays: a study episode still hands the arm back and forth, so who
        # holds it is the more important half of the status line.
        if study_mode == 1:
            return f"ep number: {episode_index} · long-press B to home"
        return f"ep number: {episode_index}"

    def _set_hud_note(text: str | None = None) -> None:
        if _AR_BRIDGE is None:
            return
        _AR_BRIDGE.set_status_note(text if text is not None else _hud_episode_note())

    with contextlib.ExitStack() as stack:
        # Study sessions skip the interactive outcome prompt so Stroop and the
        # episode chain are not blocked on stdin.
        if quest_rec is not None:
            stack.callback(quest_rec.close)
        if terminal_m is not None:
            stack.callback(terminal_m.close)
        for cam in cameras.values():
            stack.enter_context(cam)
        stack.callback(operator.close)
        if gripper is not None:
            stack.enter_context(gripper)
        if gripper_state_cache is not None:
            stack.enter_context(gripper_state_cache)
        stack.enter_context(recorder)
        stack.callback(loop_rate.newline)
        if show_feed:
            stack.callback(cv2.destroyAllWindows)

        if _AR_BRIDGE is not None:
            _AR_BRIDGE.set_authority("resetting")
            _stop_stroop_session(_AR_BRIDGE)
            _AR_BRIDGE.set_status_note("homing")
        # print("  Homing at session start…", flush=True)
        _home_policy_reset(
            robot,
            reset_joint_config,
            gripper=gripper,
            gripper_meta=gc,
            max_width_m=float(gc.get("max_width_m", 0.085)),
        )
        release_authority = getattr(operator, "release_authority", None)
        if callable(release_authority):
            release_authority()
        if _AR_BRIDGE is not None:
            _AR_BRIDGE.set_authority("idle")
            _stop_stroop_session(_AR_BRIDGE)

        while True:
            robot.recover_from_errors()
            # Drain any motions that might be left over
            robot.join_motion(2)

            if enter_gate_enabled() and not enter_started and not recorder.recording:
                if terminal_m is not None:
                    terminal_m.pause()
                wait_for_enter(
                    "\n  Press Enter to wait for short-press B (ep_start).\n"
                    "  Press Enter again during an episode to stop and exit."
                )
                enter_started = True
                start_pending = True

            if start_pending:
                start_pending = False
                episode_index += 1
                session_started = True
                _set_hud_note()
                human_control = False
                release_authority = getattr(
                    operator, "release_authority", None)
                if callable(release_authority):
                    release_authority()
                # Drain leftover long-B from ep_stop so wait-for-short-B is clean.
                _clear_stale_b_edges(operator)
                if _AR_BRIDGE is not None:
                    _AR_BRIDGE.set_authority("idle")
                    _AR_BRIDGE.set_intervention_active(False)
                    _stop_stroop_session(_AR_BRIDGE)
                _wait_for_ep_start_b(
                    operator,
                    _AR_BRIDGE,
                    robot,
                    reset_joint_config,
                    episode_index,
                    terminal_m=terminal_m,
                )
                # MODE=1 begins in human control; MODE=2/3 begin on the policy.
                grant_authority = getattr(operator, "grant_authority", None)
                release_authority = getattr(operator, "release_authority", None)
                if study_mode == 1:
                    if callable(grant_authority):
                        grant_authority()
                    human_control = True
                    # print("  ep_start — HUMAN control.")
                else:
                    if callable(release_authority):
                        release_authority()
                    human_control = False
                    # print("  ep_start — POLICY control.")
                recorder.set_metadata(
                    prompt=prompt,
                    study_mode=study_mode,
                    study_episode=episode_index,
                )
                nonex_prefix = os.environ.get("NONEX_EPISODE_PREFIX", "").strip()
                if nonex_prefix:
                    recorder.start(
                        episode_dirname=f"{nonex_prefix}_{time.strftime('%Y%m%d_%H%M%S')}"
                    )
                    _nonex_append_play_order(save_root, nonex_prefix)
                else:
                    recorder.start()
                if study_mode == 1:
                    tape_stiffness = _oc.get(
                        "joint_stiffness",
                        [160.0, 160.0, 160.0, 160.0, 90.0, 75.0, 45.0],
                    )
                    tape_period = 0.002
                else:
                    tape_stiffness = pic.joint_stiffness
                    tape_period = float(pic.get("period", 0.001))
                tape_begin_episode(
                    q_home=reset_joint_config,
                    gripper_open=bool(gripper_open),
                    joint_stiffness=tape_stiffness,
                    tracker_period_s=tape_period,
                    gc=gc,
                    cameras=cameras,
                    source="pi_study",
                    prompt=prompt,
                )
                if enter_gate_enabled():
                    if terminal_m is not None:
                        terminal_m.pause()
                    start_enter_stop_watch(
                        "  Press Enter to stop recording and exit."
                    )
                if disc_trigger is not None:
                    disc_trigger.reset_episode()
                # Per-episode clutch robot-state logs next to the mcap:
                # {stamp}_original.jsonl and {stamp}_undo_stripped.jsonl
                ep_title = getattr(recorder, "_start_name", None) or f"ep{episode_index}"
                ep_dir = getattr(recorder, "_episode_dir", None) or (
                    save_root / "clutch_logs"
                )
                clutch_undo.begin_episode(str(ep_title), log_dir=ep_dir)
                _quest_rec_set_episode(quest_rec, Path(ep_dir))
                loop_rate.newline()
                print(f"  Recording → {ep_dir}", flush=True)
                print(
                    "  Enter saves this episode. Type t to start the next.",
                    flush=True,
                )
                # print(
                #     f"  [clutch-undo] episode logs → {clutch_undo.original_log_path()} "
                #     f"+ {clutch_undo.stripped_log_path().name}",
                #     flush=True,
                # )
                if _AR_BRIDGE is not None:
                    begin_episode_running(
                        _AR_BRIDGE,
                        Path(ep_dir),
                        study_mode=study_mode,
                        episode_index=episode_index,
                        prompt=prompt,
                    )
                pending_label_path = recorder._path  # for mid-recording Ctrl+C
                buzz_recording(started=True)
                with contextlib.suppress(Exception):
                    write_episode_repro(
                        episode_path=recorder.path,
                        instruction=prompt,
                        cfg=cfg,
                        cameras=cameras,
                        exterior_name=exterior_name,
                        wrist_name=wrist_name,
                        policy_depth_mode=policy_depth_mode,
                        policy_info=policy_info,
                        runtime={
                            **repro_runtime,
                            "script": "pi_study.py",
                            "study_mode": study_mode,
                            "study_episode": episode_index,
                        },
                    )
                if _AR_BRIDGE is not None:
                    _AR_BRIDGE.set_task_prompt(prompt)
                    _set_hud_note()
                    if study_mode == 1:
                        _AR_BRIDGE.set_authority("human")
                        _AR_BRIDGE.set_intervention_active(True)
                    else:
                        _AR_BRIDGE.set_authority("policy")
                        _AR_BRIDGE.set_intervention_active(False)

            if reset_pending:
                reset_pending = False
                print("  Resetting to start config (release LEFT to stop)...")
                if _AR_BRIDGE is not None and session_started:
                    _AR_BRIDGE.set_authority("resetting")
                    _AR_BRIDGE.set_intervention_active(False)
                robot.move(JointMotion(
                    JointState(reset_joint_config),
                    relative_dynamics_factor=0.1,
                ), asynchronous=True)
                stopped_early = False
                while not robot.join_motion(0.01):
                    command = operator.poll()
                    if command is not None and operator.reset_is_hold_action and not command.reset_held:
                        robot.move(JointStopMotion())
                        stopped_early = True
                        break
                if stopped_early:
                    robot.join_motion(2)
                print("  Reset stopped." if stopped_early else "  Reset complete.")
                operator.acknowledge_reset()

            previous_authority = None
            last_pointcloud_timestamp = None

            # Chunk execution state, reset whenever the operator disables.
            chunk = None
            chunk_index = 0
            ar_publish_ghost = False  # True only on the tick after a new π infer
            policy_replan_step = 0    # n-th inference of the episode
            hidden_shape_warned = False
            hidden_absent_warned = False
            last_sequence = 0         # sequence of the most recent recorded step
            applied_action = None     # action actually executed this tick
            action_source = ""
            # The same step in both action spaces, sticky like applied_action.
            applied_joint_position = None
            applied_joint_velocity = None
            applied_gripper = None
            joint_velocity_source = None
            capped_steps = 0          # ACTION=jointpos steps held to max_joint_delta
            last_cap_warning = 0.0
            preview_chunk = None      # policy prediction shown during takeover
            previewer = None
            # Imported unconditionally: the POLICY ghost path uses chunk_to_ghost
            # too, so hiding it behind the preview flag would break ghosts
            # whenever preview was disabled.
            from preview_inference import PreviewInferencer, chunk_to_ghost

            # Not gated on the AR bridge: the chunks are recorded whether or not
            # there is a headset to draw them on, and a run with no bridge would
            # otherwise silently lose every hidden state under human control.
            if preview_takeover:
                previewer = PreviewInferencer(
                    policy_client,
                    lock=_INFER_LOCK,
                    hz=preview_hz,
                    on_error=lambda exc: print(
                        f"\n  [preview] inference failed: {exc}", flush=True),
                )
                if _AR_BRIDGE is not None:
                    _AR_BRIDGE.set_preview_during_takeover(True)
                print(f"  [preview] π keeps running during takeover at "
                      f"{preview_hz:.1f} Hz — chunks are drawn and recorded, "
                      f"never commanded", flush=True)

            def log_policy_inference(hidden, *, sequence, chunk, authority,
                                     executed, infer_ms, task, features=None):
                """Record one π inference, whoever was driving when it ran.

                Policy control and human control differ only in what the arm did
                with the chunk, which is what authority/executed carry. Routing
                both through here is what makes a takeover produce the same rows
                a rollout does, instead of a second format to reconcile later.
                """
                nonlocal policy_replan_step, hidden_shape_warned
                nonlocal hidden_absent_warned
                # π's internal state, when the server exposes it
                # (jeffy-openpi-hidden returns it under diagnostics).
                if hidden is None:
                    message = (
                        "Policy server returned no diagnostics.hidden_final. "
                        "Discriminator hidden states cannot be recorded. Restart "
                        "the policy server with OPENPI_LOG_HIDDEN=1."
                    )
                    if require_policy_hidden:
                        raise RuntimeError(message)
                    if not hidden_absent_warned:
                        hidden_absent_warned = True
                        loop_rate.newline()
                        print(f"  [hidden] {message}")
                    return
                h = np.asarray(hidden, dtype=np.float32)
                if h.ndim != 2 or h.shape[0] != len(chunk):
                    # A mismatch means we would be storing something other than
                    # one row per action; say so once rather than silently
                    # recording a wrong tensor.
                    message = (
                        f"Expected hidden shape [{len(chunk)}, width], got "
                        f"{list(h.shape)}. Discriminator hidden state was not "
                        "stored."
                    )
                    if require_policy_hidden:
                        raise RuntimeError(message)
                    if not hidden_shape_warned:
                        hidden_shape_warned = True
                        loop_rate.newline()
                        print(f"  [hidden] {message}")
                    return
                # One counter across both authorities, so replan_step orders
                # every inference of the episode rather than only the commanded
                # ones and gaps in it mean dropped inferences, not takeovers.
                policy_replan_step += 1
                stored_shape = recorder.log_policy_hidden(
                    sequence, h,
                    replan_step=policy_replan_step,
                    task=task, infer_ms=infer_ms,
                    authority=authority, executed=executed,
                    actions=chunk,
                    # serve_policy.py --samples N: detector features (all N
                    # chunks, hidden means, prefix mean) -> policy_features.npz
                    features=features,
                )
                if require_policy_hidden and stored_shape is None:
                    raise RuntimeError(
                        "Recorder rejected diagnostics.hidden_final; "
                        "discriminator hidden state was not queued for storage."
                    )

            step_deadline = 0.0
            q_to = None
            hold_target = None
            last_gripper_position = None
            last_gripper_observation = None
            last_hold_warning = 0.0
            # Keep the measured start flag. Resetting to None made the first
            # trigger always command open, which is a no-op if the jaw is open.
            anchor_serial = None
            anchor_pos = None
            anchor_rot = None
            prev_target_pos = None
            prev_target_rot = None
            last_cmd_time = None
            target_vel_pos = np.zeros(3, dtype=float)
            target_vel_rot = np.zeros(3, dtype=float)
            hand_gate_pos = None
            hand_gate_rot = None
            last_q_cmd = None
            last_dq_cmd = np.zeros(7, dtype=float)
            last_dq_dt = None
            q_pref_ik = None
            rest_ref_pos = None
            rest_ref_rot = None
            rest_ref_t = None
            ik_solver = None
            clutch_log = None
            fine_motion_scale = 1.0
            local_pos_gain = 1.0
            wrist_target_q7 = None
            wrist_vel_q7 = 0.0
            last_wrist_time = None
            hold_locked = False
            hold_still_since = None
            hold_freeze_pos = None
            hold_ref_dp = None
            last_seen_mode_button_count = 0
            last_seen_control_toggle_count = 0
            last_undo_a_press_t = None
            last_undo_b_press_t = None
            mode1_long_b_t = None
            last_undo_buzz_t = 0.0
            undo_counters_synced = False
            oculus_home_press_time = None
            ar_a_missing_warned = False
            ar_undo_hint_printed = False
            prev_clutch_engaged = False
            session_started_at = time.monotonic()
            if human_control:
                ik_solver = DiffIKSolver(
                    damping=float(_oc.get("ik_damping", 0.08)),
                    pos_weight=float(_oc.get("ik_pos_weight", 1.0)),
                    rot_weight=float(_oc.get("ik_rot_weight", 2.5)),
                    max_dq=takeover_ik_max_dq,
                    nullspace_gain=float(_oc.get("ik_nullspace_gain", 0.4)),
                    wrist_null_weight=float(_oc.get("ik_wrist_null_weight", 3.0)),
                    locked_joints=(6,) if wrist_joystick_only else (),
                )
                joint_stiffness = list(
                    _oc.get(
                        "joint_stiffness",
                        [160.0, 160.0, 160.0, 160.0, 90.0, 75.0, 45.0],
                    )
                )
                if len(joint_stiffness) >= 7:
                    joint_stiffness[6] = max(float(joint_stiffness[6]), 45.0)
                session = instrument_tracker_session(robot.start_joint_impedance_tracker(
                    passthrough_joint,
                    policy_transport="import",
                    period=0.002,
                    stiffness=[float(v) for v in joint_stiffness],
                    lower_joint_limits=DEFAULT_LOWER_JOINT_LIMITS,
                    upper_joint_limits=DEFAULT_UPPER_JOINT_LIMITS,
                ))
                print(
                    "  [takeover] diff-IK joint session (teleop_dev parity: "
                    f"{1.0 / takeover_cmd_period:.0f} Hz, "
                    f"lin≤{takeover_max_linear_speed:.2f} m/s "
                    f"ang≤{takeover_max_angular_speed:.2f} rad/s "
                    f"lead≤{takeover_max_lead_m:.3f} m, "
                    f"ik_v≤{takeover_ik_vel_margin:.2f}, "
                    f"dq≤{takeover_ik_max_dq:.3f}, "
                    f"j7≤{(max(float(wrist_js_max_rate), 1.20) if study_mode == 1 else min(float(wrist_js_max_rate), 0.28)):.2f} rad/s, "
                    f"j7_K≥{joint_stiffness[6]:.0f})",
                    flush=True,
                )
            else:
                session = instrument_tracker_session(robot.start_joint_impedance_tracker(
                    period=float(pic.get("period", 0.001)),
                    stiffness=pic.joint_stiffness,
                    damping=pic.joint_damping,
                    cartesian_stiffness=pic.cartesian_stiffness,
                    cartesian_damping=pic.cartesian_damping,
                    lower_joint_limits=DEFAULT_LOWER_JOINT_LIMITS,
                    upper_joint_limits=DEFAULT_UPPER_JOINT_LIMITS,
                ))
                _ar_diag_gains(pic.joint_stiffness, pic.joint_damping)
            try:
                try:
                    # Wait for the first libfranka motion-callback sample before the control loop.
                    _state_deadline = time.monotonic() + 3.0
                    while True:
                        try:
                            robot.get_last_teleop_state()
                            break
                        except RuntimeError:
                            if time.monotonic() > _state_deadline:
                                raise RuntimeError(
                                    "No state from the impedance controller within 3s — "
                                    "check Desk execution mode, brakes open, and that no "
                                    "other program holds the robot."
                                )
                            time.sleep(0.01)

                    tick_deadline: float | None = None
                    while True:
                        # Pace the tick. The FR3 measures a position reference's
                        # velocity over the gap to the NEXT reference, not over
                        # the interval the step was sized against, so an unpaced
                        # loop makes every step's effective rate a lottery: a
                        # legal 0.20 rad/s step sized for 30 ms is 6 mrad, and
                        # 6 mrad landing 0.5 ms later reads as 12 rad/s. Gaps
                        # here spanned two orders of magnitude -- the poll-returns
                        # -None path below spins outright -- so the speed reflex
                        # fired at random while the arm crawled, which is why
                        # lowering the speed caps never fixed it.
                        # Only while the operator drives: the policy path streams
                        # references on its own control_hz schedule and pacing it
                        # would just cost the recorder samples.
                        if human_control and tick_deadline is not None:
                            slack = tick_deadline - time.monotonic()
                            if slack > 0.0:
                                time.sleep(slack)
                        tick_deadline = time.monotonic() + takeover_cmd_period
                        loop_rate.start_tick()

                        if enter_gate_enabled() and enter_stop_requested():
                            loop_rate.newline()
                            print("  Enter — stopping recording and exiting.", flush=True)
                            if recorder.recording:
                                if _AR_BRIDGE is not None:
                                    recorder.set_metadata(
                                        **_stroop_episode_metadata(_AR_BRIDGE))
                                end_episode_running(
                                    _AR_BRIDGE,
                                    Path(ep_dir) if ep_dir else recorder.path,
                                    study_mode=study_mode,
                                    episode_index=episode_index,
                                    prompt=prompt,
                                    stop_reason="enter",
                                )
                                recorder.stop()
                                tape_finish_episode()
                                buzz_recording(started=False)
                                pending_label_path = None
                            exit_after_episode = True
                            break

                        command = operator.poll()
                        terminal_stop = None
                        if terminal_m is not None and terminal_m.take_enter():
                            terminal_stop = "enter"
                        elif terminal_m is not None and terminal_m.take_f():
                            terminal_stop = "long_b"
                        if terminal_stop is not None:
                            if command is None:
                                command = OperatorCommand(
                                    translation=np.zeros(3, dtype=float),
                                    rotation=np.zeros(3, dtype=float),
                                    motion_enabled=False,
                                    motion_frame="base",
                                    toggle_recording=True,
                                )
                            else:
                                command = dataclasses.replace(
                                    command, toggle_recording=True,
                                )
                        # MODE=1 is clutch-on teleop. Long B must end the
                        # episode even if the adapter reserved short B for undo.
                        if study_mode == 1 and recorder.recording:
                            held_now = bool(
                                command is not None
                                and getattr(command, "control_button_held", False)
                            )
                            if held_now:
                                if mode1_long_b_t is None:
                                    mode1_long_b_t = time.monotonic()
                                elif (
                                    time.monotonic() - mode1_long_b_t
                                    >= RESET_LONG_PRESS_S
                                ):
                                    command = dataclasses.replace(
                                        command, toggle_recording=True,
                                    )
                                    mode1_long_b_t = None
                            else:
                                mode1_long_b_t = None
                        if command is None:
                            if recorder.recording and human_control:
                                # teleop_dev continues on a quiet sample instead of
                                # treating grip as released — substituting a neutral
                                # command here dropped clutch every poll timeout and
                                # made takeover feel sluggish vs teleop_dev.
                                loop_rate.finish_tick()
                                continue
                            loop_rate.finish_tick()
                            # Nothing to do this tick, so yield the GIL rather
                            # than spinning on it. Unpaced, this path starves the
                            # AR bridge, camera and gripper threads badly enough
                            # to show as 170 ms+ loop gaps. See _PI_IDLE_SLEEP.
                            if recorder.recording:
                                command = _policy_neutral_command()
                            elif _PI_IDLE_SLEEP > 0.0:
                                time.sleep(_PI_IDLE_SLEEP)
                                continue
                            else:
                                continue

                        if command.toggle_recording:
                            loop_rate.newline()
                            if recorder.recording:
                                if _AR_BRIDGE is not None:
                                    # Before stop(): metadata.json is written
                                    # from there, so anything set afterwards
                                    # would miss the file it belongs in.
                                    recorder.set_metadata(
                                        **_stroop_episode_metadata(_AR_BRIDGE))
                                    end_episode_running(
                                        _AR_BRIDGE,
                                        Path(ep_dir) if ep_dir else recorder.path,
                                        study_mode=study_mode,
                                        episode_index=episode_index,
                                        prompt=prompt,
                                        stop_reason=terminal_stop or "long_b",
                                    )
                                recorder.stop()
                                tape_finish_episode()
                                _nonex_write_cond1_report(
                                    Path(ep_dir) if ep_dir else recorder.path,
                                    episode_index=episode_index,
                                    bridge=_AR_BRIDGE,
                                )
                                buzz_recording(started=False)
                                pending_label_path = None
                                saved_dir = Path(ep_dir) if ep_dir else save_root
                                print(f"  Episode {episode_index} saved → {saved_dir}")
                                # ep_stop → home → wait short B for next.
                                if _AR_BRIDGE is not None:
                                    _AR_BRIDGE.set_authority("resetting")
                                    _AR_BRIDGE.set_intervention_active(False)
                                    _stop_stroop_session(_AR_BRIDGE)
                                    _set_hud_note("homing")
                                print("  Homing after ep_stop…", flush=True)
                                _home_policy_reset(
                                    robot,
                                    reset_joint_config,
                                    gripper=gripper,
                                    gripper_meta=gc,
                                    max_width_m=float(gc.get("max_width_m", 0.085)),
                                )
                                human_control = False
                                release_authority = getattr(
                                    operator, "release_authority", None)
                                if callable(release_authority):
                                    release_authority()
                                if _AR_BRIDGE is not None:
                                    _AR_BRIDGE.set_authority("idle")
                                    _stop_stroop_session(_AR_BRIDGE)
                                # After homing, as MODE=policy does: the arm is
                                # parked while the terminal waits for an answer.
                                if log_outcome:
                                    terminal_m.pause()
                                    quiet = getattr(operator, "quiet", None)
                                    try:
                                        with (quiet() if callable(quiet)
                                              else contextlib.nullcontext()):
                                            prompt_outcome(
                                                recorder.path, prompt,
                                                log_user_episode=False,
                                            )
                                    finally:
                                        terminal_m.resume()
                                start_pending = True
                                break
                            # Long B while idle does not start an episode.
                            continue
                        if command.reset_requested:
                            reset_pending = True
                        # Hold A no longer reverts. Drain headset hold-A events
                        # (ar_revert) so they cannot queue up; unlock uses them
                        # only while RobotLocked.
                        if _AR_BRIDGE is not None:
                            _AR_BRIDGE.discard_revert_request()

                        teleop_state = robot.get_last_teleop_state()
                        joint_pos = np.asarray(teleop_state["q"], dtype=float)
                        joint_vel = np.asarray(teleop_state["dq"], dtype=float)
                        # tau_ext_hat_filtered/K_F_ext_hat_K/O_dP_EE_est feed only the
                        # recorder's diagnostics below, never control math, so a zero
                        # fallback is safe. They've been observed missing when the
                        # zero_franky SERVER (the separate process on the robot side)
                        # runs an older release than this client's zero_franky version
                        # — its state payload predates one of these fields. Warn once
                        # per field instead of crashing the whole study session.
                        for _field, _shape in (
                            ("tau_ext_hat_filtered", 7),
                            ("K_F_ext_hat_K", 6),
                            ("O_dP_EE_est", 6),
                        ):
                            if _field not in teleop_state and _field not in missing_state_fields_warned:
                                missing_state_fields_warned.add(_field)
                                loop_rate.newline()
                                print(
                                    f"  [robot] teleop state is missing '{_field}' — the"
                                    " zero_franky server likely predates this client's"
                                    " zero_franky version. Logging zeros for it instead"
                                    " of crashing; fix by matching server/client"
                                    " zero_franky versions.",
                                    flush=True,
                                )
                        joint_effort = np.asarray(
                            teleop_state.get("tau_ext_hat_filtered", [0.0] * 7), dtype=float
                        )
                        ext_wrench = np.asarray(
                            teleop_state.get("K_F_ext_hat_K", [0.0] * 6), dtype=float
                        )
                        measured_twist = np.asarray(
                            teleop_state.get("O_dP_EE_est", [0.0] * 6), dtype=float
                        )
                        measured_pose = np.asarray(teleop_state["O_T_EE"], dtype=float).reshape(4, 4)
                        robot_abs_time = float(teleop_state["abs_time"])
                        robot_pos = measured_pose[:3, 3]
                        robot_rot = measured_pose[:3, :3]

                        # Only a snapshot whose robot-side timestamp ADVANCED says
                        # anything: zero_franky republishes the last state it received,
                        # so a faulted controller reads as a live arm holding whatever
                        # it was doing forever. The stream stopping IS the fault, and
                        # saying so here beats waiting for the exception, which
                        # libfranka only raises when the motion is joined.
                        _now_mono = time.monotonic()
                        if robot_abs_time != last_state_abs:
                            last_state_abs = robot_abs_time
                            last_state_change_t = _now_mono
                            freeze_reported = False
                            dq_trace.append(
                                (
                                    _now_mono,
                                    np.abs(np.asarray(last_dq_cmd, dtype=float))
                                    / max(float(last_dq_dt or takeover_cmd_period), 1e-4),
                                    np.abs(joint_vel[:7]),
                                )
                            )
                            del dq_trace[:-80]
                        elif (
                            last_state_change_t is not None
                            and not freeze_reported
                            and _now_mono - last_state_change_t > 0.4
                        ):
                            freeze_reported = True
                            loop_rate.newline()
                            print(
                                "  [robot] state stopped advancing"
                                f" {_now_mono - last_state_change_t:.2f}s ago — the"
                                " controller has faulted or the link is down.",
                                flush=True,
                            )
                            _dump_dq_trace(dq_trace, takeover_ik_vel_margin * 2.175)

                        if human_control:
                            robot_unresponsive = (
                                last_state_change_t is not None
                                and _now_mono - last_state_change_t >= 0.5
                            )
                            grip_held = bool(command.clutch_engaged)
                            trigger_held = bool((command.buttons >> 1) & 1)
                            home_combo_active = (
                                grip_held
                                and trigger_held
                                and command.mode_button_held
                                and not command.control_button_held
                            )

                            undo_gesture_pending = False
                            redo_gesture_pending = False
                            undo_source = ""
                            if not undo_counters_synced:
                                # Avoid treating the cumulative stream counters as
                                # a multi-press burst on the first human tick.
                                last_seen_mode_button_count = int(
                                    command.mode_button_count
                                )
                                last_seen_control_toggle_count = int(
                                    command.control_toggle_count
                                )
                                undo_counters_synced = True
                                if not ar_undo_hint_printed:
                                    ar_undo_hint_printed = True
                                    loop_rate.newline()
                                    # print(
                                    #     "  [clutch-undo] double-tap A to undo "
                                    #     "(triple-tap A = redo). On AR, double-tap B "
                                    #     "when A is missing on the pose stream. "
                                    #     "Trigger toggles gripper immediately.",
                                    #     flush=True,
                                    # )

                            if (
                                not robot_unresponsive
                                and not clutch_undo.operator_blocked
                                and not home_combo_active
                            ):
                                # --- A double/triple (ADB / when app sends a) ---
                                mode_count = int(command.mode_button_count)
                                if mode_count > last_seen_mode_button_count:
                                    new_presses = (
                                        mode_count - last_seen_mode_button_count
                                    )
                                    last_seen_mode_button_count = mode_count
                                    now_a = _now_mono
                                    if new_presses >= 3:
                                        redo_gesture_pending = True
                                        undo_source = "A×3"
                                        last_undo_a_press_t = None
                                    elif (
                                        new_presses >= 2
                                        or (
                                            last_undo_a_press_t is not None
                                            and now_a - last_undo_a_press_t
                                            <= UNDO_A_DOUBLE_PRESS_S
                                        )
                                    ):
                                        undo_gesture_pending = True
                                        undo_source = "A×2"
                                        last_undo_a_press_t = None
                                    else:
                                        last_undo_a_press_t = now_a
                                elif (
                                    last_undo_a_press_t is not None
                                    and _now_mono - last_undo_a_press_t
                                    > UNDO_A_DOUBLE_PRESS_S
                                ):
                                    last_undo_a_press_t = None

                                # --- AR primary: double-tap B (A missing on pose stream) ---
                                # While grip held: adapter reserves B (no hand-back).
                                # Grip released: adapter defers first short-B authority
                                # so the second tap can undo instead of handing back.
                                b_count = int(command.control_toggle_count)
                                if b_count > last_seen_control_toggle_count:
                                    new_b = b_count - last_seen_control_toggle_count
                                    last_seen_control_toggle_count = b_count
                                    if (
                                        not command.mode_button_held
                                        and not undo_gesture_pending
                                        and not redo_gesture_pending
                                    ):
                                        now_b = _now_mono
                                        if new_b >= 3:
                                            redo_gesture_pending = True
                                            undo_source = "B×3"
                                            last_undo_b_press_t = None
                                        elif (
                                            new_b >= 2
                                            or (
                                                last_undo_b_press_t is not None
                                                and now_b - last_undo_b_press_t
                                                <= UNDO_A_DOUBLE_PRESS_S
                                            )
                                        ):
                                            undo_gesture_pending = True
                                            undo_source = (
                                                "grip+B×2" if grip_held else "B×2"
                                            )
                                            last_undo_b_press_t = None
                                            loop_rate.newline()
                                            print(
                                                f"  [clutch-undo] {undo_source} → undo",
                                                flush=True,
                                            )
                                        else:
                                            last_undo_b_press_t = now_b
                                elif (
                                    last_undo_b_press_t is not None
                                    and _now_mono - last_undo_b_press_t
                                    > UNDO_A_DOUBLE_PRESS_S
                                ):
                                    last_undo_b_press_t = None

                            # Home: hold grip+trigger+A (teleop_dev parity).
                            if home_combo_active:
                                if oculus_home_press_time is None:
                                    oculus_home_press_time = _now_mono
                                    last_seen_mode_button_count = int(
                                        command.mode_button_count
                                    )
                                elif (
                                    not robot_unresponsive
                                    and _now_mono - oculus_home_press_time
                                    >= RESET_LONG_PRESS_S
                                ):
                                    reset_pending = True
                                    oculus_home_press_time = None
                                    loop_rate.newline()
                                    print(
                                        f"  [teleop] Homing — held GRIP+TRIGGER+A for "
                                        f"{RESET_LONG_PRESS_S:.1f}s.",
                                        flush=True,
                                    )
                            else:
                                oculus_home_press_time = None

                            if undo_gesture_pending or redo_gesture_pending:
                                if clutch_log is not None:
                                    if undo_gesture_pending:
                                        # Commit the in-progress clutch so undo can
                                        # peel it. cancel_active left "Nothing to
                                        # undo" when the only segment was still open.
                                        clutch_undo.end_clutch(
                                            joint_pos[:7],
                                            robot_pos,
                                            robot_rot,
                                            recorder_seq=last_sequence,
                                        )
                                        loop_rate.newline()
                                        print(
                                            f"  [clutch-undo] committed active "
                                            f"#{clutch_undo.committed_count()} "
                                            f"before {undo_source or 'undo'}",
                                            flush=True,
                                        )
                                    else:
                                        clutch_undo.cancel_active_clutch()
                                    clutch_log = None
                                    anchor_pos = None
                                    anchor_rot = None
                                    anchor_serial = None
                                if redo_gesture_pending:
                                    plan = clutch_undo.request_redo()
                                    action_label = "Redo"
                                else:
                                    plan = clutch_undo.request_undo()
                                    action_label = "Undo"
                                if plan is not None:
                                    loop_rate.newline()
                                    print(
                                        f"  [clutch-undo] {action_label} clutch "
                                        f"#{plan.segment.segment_id} via {undo_source or '?'} — "
                                        f"replaying {plan.duration_s:.2f} s at recorded speed "
                                        f"({clutch_undo.committed_count()} committed)…",
                                        flush=True,
                                    )
                                    prev_target_pos = robot_pos.copy()
                                    prev_target_rot = robot_rot.copy()
                                    target_pos = prev_target_pos.copy()
                                    target_rot = prev_target_rot.copy()
                                    target_vel_pos = np.zeros(3, dtype=float)
                                    target_vel_rot = np.zeros(3, dtype=float)
                                    last_q_cmd = np.asarray(
                                        joint_pos[:7], dtype=float
                                    ).copy()
                                    last_dq_cmd = np.zeros(7, dtype=float)
                                    q_pref_ik = last_q_cmd.copy()
                                    last_cmd_time = _now_mono
                                else:
                                    loop_rate.newline()
                                    print(
                                        f"  [clutch-undo] Nothing to "
                                        f"{'redo' if redo_gesture_pending else 'undo'}.",
                                        flush=True,
                                    )
                                undo_gesture_pending = False
                                redo_gesture_pending = False
                            if clutch_undo.buzzing_until_redo:
                                if _now_mono - last_undo_buzz_t >= 0.55:
                                    pulse = getattr(operator, "pulse_haptic", None)
                                    if callable(pulse):
                                        pulse()
                                    last_undo_buzz_t = _now_mono
                            if (
                                _now_mono - session_started_at >= 3.0
                                and last_state_change_t is not None
                                and _now_mono - last_state_change_t >= ROBOT_STALE_LOCK_S
                            ):
                                raise RobotLocked(
                                    "the arm stopped responding "
                                    f"({_now_mono - last_state_change_t:.1f}s without "
                                    "robot callbacks)"
                                )

                        # --- study authority rules ---------------------------------
                        # No idle teleop: outside a recording, B cannot drive.
                        want_human = bool(
                            command.motion_enabled and not command.reset_requested)
                        m_takeover = False
                        takeover_source = None
                        if (
                            study_mode == 3
                            and recorder.recording
                            and not human_control
                        ):
                            if terminal_m is not None and terminal_m.take():
                                m_takeover = True
                                takeover_source = "terminal-m"
                            elif disc_trigger is not None and disc_trigger.take():
                                m_takeover = True
                                takeover_source = "discriminator"
                            if m_takeover:
                                grant_authority = getattr(operator, "grant_authority", None)
                                if callable(grant_authority):
                                    grant_authority()
                                want_human = True
                                if takeover_source == "discriminator":
                                    alarm_discriminator()
                                loop_rate.newline()
                                print(
                                    f"  [mode3] intervention via {takeover_source}",
                                    flush=True,
                                )

                        if not recorder.recording:
                            # Reject idle teleop for every study mode.
                            if want_human or human_control:
                                release_authority = getattr(
                                    operator, "release_authority", None)
                                if callable(release_authority):
                                    release_authority()
                                if human_control:
                                    human_control = False
                                    loop_rate.newline()
                                    print("  Idle teleop disabled in study mode.")
                                    break
                            want_human = False
                        elif study_mode == 1:
                            # Full teleop episode: stay human; ignore B tap.
                            grant_authority = getattr(operator, "grant_authority", None)
                            if callable(grant_authority):
                                grant_authority()
                            want_human = True
                        elif study_mode == 3 and not m_takeover:
                            # B may only hand back (human→policy), never take over.
                            if want_human and not human_control:
                                release_authority = getattr(
                                    operator, "release_authority", None)
                                if callable(release_authority):
                                    release_authority()
                                want_human = False
                            # want_human False while human_control True = B handback.

                        if want_human != human_control:
                            human_control = want_human
                            if human_control:
                                if disc_trigger is not None:
                                    disc_trigger.disarm()
                            else:
                                if disc_trigger is not None:
                                    disc_trigger.rearm()
                            loop_rate.newline()
                            # print("  HUMAN control" if human_control else "  handing back to policy")
                            if _AR_BRIDGE is not None:
                                if human_control:
                                    # Open pose streaming immediately — do not
                                    # wait for the next authority-diff tick
                                    # (this branch breaks before that).
                                    _AR_BRIDGE.set_authority("human")
                                    _AR_BRIDGE.set_intervention_active(True)
                                else:
                                    _AR_BRIDGE.set_attention_cue(False)
                                    _AR_BRIDGE.set_authority("policy")
                                    _AR_BRIDGE.set_intervention_active(False)
                            buzz_takeover(human_control)
                            break

                        policy_active = recorder.recording and not command.reset_requested
                        # Between episodes: "resetting" on the bridge; Stroop is
                        # off until the next recorder.start().
                        if policy_active or human_control:
                            authority = "human" if human_control else "policy"
                        elif session_started:
                            authority = "resetting"
                        else:
                            authority = "idle"
                        if authority != previous_authority:
                            chunk = None
                            chunk_index = 0
                            ar_publish_ghost = False
                            step_deadline = 0.0
                            q_to = None
                            hold_target = None
                            # An inference started under the previous authority
                            # would otherwise be collected and logged under the
                            # new one, mislabelling the very boundary these
                            # records exist to mark.
                            preview_chunk = None
                            if previewer is not None:
                                previewer.take()
                            if _AR_BRIDGE is not None:
                                # Ghosts only while policy runs an episode.
                                # Human → intervention HUD; idle → no ghosts.
                                # MODE=1: never project ghost chunks.
                                _AR_BRIDGE.set_authority(authority)
                                _AR_BRIDGE.set_intervention_active(authority == "human")
                                if study_mode == 1 or not _AR_GHOSTS_ENABLED:
                                    _AR_BRIDGE.set_ghosts_enabled(False)
                                else:
                                    _AR_BRIDGE.set_ghosts_enabled(
                                        authority == "policy" or previewer is not None)
                                _AR_BRIDGE.clear_chunk()
                                _set_hud_note()
                            loop_rate.newline()
                            # print(f"  {authority.upper()} control")
                        previous_authority = authority

                        max_width_m = gc.get("max_width_m", 0.085)
                        if gripper_state_cache is not None:
                            measured_width_m, motor_current_ma, object_detection, gripper_state_age_s = (
                                gripper_state_cache.latest_telemetry(max_width_m=max_width_m)
                            )
                        else:
                            measured_width_m = motor_current_ma = object_detection = gripper_state_age_s = None
                        if measured_width_m is not None:
                            gripper_position = float(
                                np.clip(1.0 - measured_width_m / max_width_m, 0.0, 1.0)
                            )
                            last_gripper_observation = gripper_position
                        elif gripper_state_cache is None:
                            gripper_position = 0.0  # no gripper; the dimension is constant
                        else:
                            gripper_position = last_gripper_observation
                        if disc_trigger is not None and recorder.recording:
                            disc_trigger.observe_gripper(
                                measured_width_m, time.monotonic()
                            )

                        if visualizer is not None:
                            visualizer.update(joint_pos)
                            visualizer.update_eef_frame(measured_pose)
                            if measured_width_m is not None:
                                visualizer.update_gripper_width(
                                    measured_width_m, max_width_m=gc.get("max_width_m", 0.085)
                                )
                            if pointcloud_enabled and pointcloud_camera is not None:
                                latest_pointcloud = pointcloud_camera.get_latest_pointcloud()
                                if latest_pointcloud is not None:
                                    points, colors, timestamp = latest_pointcloud
                                    if timestamp != last_pointcloud_timestamp:
                                        visualizer.update_pointcloud(
                                            pointcloud_frame_name
                                            or pc.get("frame_name", "/third_person_zed"),
                                            points,
                                            colors,
                                            point_size=float(pc.get("point_size", 0.01)),
                                        )
                                        last_pointcloud_timestamp = timestamp

                        now = time.monotonic()

                        # Live camera UI: refresh every control tick whenever both
                        # views have a frame (independent of policy / teleop / hold).
                        # Always write pi_feed.jpg; imshow is best-effort (run.sh style).
                        if show_feed and exterior_name in cameras and wrist_name in cameras:
                            ext_frame = cameras[exterior_name].get_latest_rgb()
                            wrist_frame = cameras[wrist_name].get_latest_rgb()
                            if ext_frame is not None and wrist_frame is not None:
                                view = compose_camera_feed(ext_frame[0], wrist_frame[0])
                                try:
                                    feed_jpg.parent.mkdir(parents=True, exist_ok=True)
                                    cv2.imwrite(str(feed_jpg), view)
                                except Exception as exc:
                                    if not feed_imshow_warned:
                                        loop_rate.newline()
                                        print(f"  [camera feed] imwrite failed: {exc}")
                                if not feed_imshow_warned:
                                    try:
                                        cv2.imshow(win, view)
                                        cv2.waitKey(1)
                                    except Exception as exc:
                                        loop_rate.newline()
                                        print(
                                            f"  [camera feed] imshow failed "
                                            f"({type(exc).__name__}: {exc}); "
                                            f"continuing file-only → {feed_jpg}"
                                        )
                                        feed_imshow_warned = True

                        if human_control:
                            if (
                                command.toggle_gripper
                                and not clutch_undo.operator_blocked
                            ):
                                toggle_gripper()
                            # Clutch-relative teleop: anchor + hand delta → deadband →
                            # speed/accel slew → lead cap → DiffIK → joint rate limiter.
                            dt_cmd = 1e-3
                            tick_ik_dq = takeover_ik_max_dq
                            tick_ik_vel_margin = takeover_ik_vel_margin
                            tick_ik_q_alpha = takeover_ik_q_smoothing
                            rot_dominant = False
                            retrace_handled = False
                            if clutch_undo.operator_blocked:
                                retrace_handled = True
                                try:
                                    q_meas_r = np.asarray(joint_pos[:7], dtype=float)
                                    if last_cmd_time is None:
                                        dt_r = takeover_cmd_period
                                    else:
                                        dt_r = min(
                                            max(1e-3, now - last_cmd_time),
                                            takeover_max_command_dt_s,
                                        )
                                    last_cmd_time = now
                                    retrace_sample = clutch_undo.tick_retrace(
                                        q_meas=q_meas_r,
                                        joint_vel=joint_vel,
                                        settle_tol_rad=float(
                                            _oc.get("retrace_settle_tol_rad", 0.025)
                                        ),
                                        ee_pos=robot_pos,
                                        ee_rot=robot_rot,
                                        recorder_seq=last_sequence,
                                    )
                                    if retrace_sample is not None:
                                        q_base = (
                                            last_q_cmd
                                            if last_q_cmd is not None
                                            else q_meas_r
                                        )
                                        retrace_plan = clutch_undo.retrace
                                        recorded_step = (
                                            segment_max_joint_step_for_dt(
                                                retrace_plan.segment, dt_r
                                            )
                                            if retrace_plan is not None
                                            else 0.0
                                        )
                                        # Keep up with 1× playback: allow at least
                                        # the recorded peak step (plus a little),
                                        # and enough to reach this tick's q_hint.
                                        # Do not cap below recorded rate (that made
                                        # undos take longer than the clutch).
                                        needed = float(
                                            np.max(
                                                np.abs(
                                                    retrace_sample.q_hint - q_base
                                                )
                                            )
                                        )
                                        max_step = max(
                                            takeover_ik_max_dq,
                                            recorded_step * 1.15,
                                            needed * 1.02,
                                            0.002,
                                        )
                                        # Accel slew fights direction reversal on
                                        # undo; disable so the arm can track 1×.
                                        q_cmd_r = limit_joint_step(
                                            q_base,
                                            retrace_sample.q_hint,
                                            dt_r,
                                            max_step=max_step,
                                            velocity_margin=min(
                                                0.95,
                                                max(takeover_ik_vel_margin, 0.85),
                                            ),
                                            prev_dq=last_dq_cmd,
                                            acceleration_margin=0.0,
                                        )
                                        prev_q_cmd = q_base.copy()
                                        last_q_cmd = np.asarray(q_cmd_r, dtype=float).copy()
                                        last_dq_cmd = last_q_cmd - prev_q_cmd
                                        q_pref_ik = last_q_cmd.copy()
                                        session.set_target(last_q_cmd.tolist(), [0.0] * 7)
                                    if (
                                        retrace_sample is not None
                                        and retrace_sample.finished
                                        and clutch_undo.retrace is not None
                                    ):
                                        plan = clutch_undo.retrace
                                        direction = plan.direction
                                        clutch_undo.finish_retrace()
                                        loop_rate.newline()
                                        if direction == "undo":
                                            print(
                                                "  [clutch-undo] Undo complete — "
                                                "control restored. Controller will "
                                                "buzz until you redo (triple-press A) "
                                                "or start a new clutch.",
                                                flush=True,
                                            )
                                        else:
                                            print(
                                                "  [clutch-undo] Redo complete — "
                                                "control restored.",
                                                flush=True,
                                            )
                                        seat = seat_teleop_after_clutch_undo(
                                            q=q_meas_r,
                                            ee_pos=robot_pos,
                                            ee_rot=robot_rot,
                                        )
                                        anchor_pos = None
                                        anchor_rot = None
                                        anchor_serial = None
                                        prev_target_pos = seat["prev_target_pos"]
                                        prev_target_rot = seat["prev_target_rot"]
                                        target_vel_pos = seat["target_vel_pos"]
                                        target_vel_rot = seat["target_vel_rot"]
                                        hand_gate_pos = seat["hand_gate_pos"]
                                        hand_gate_rot = seat["hand_gate_rot"]
                                        rest_ref_pos = seat["rest_ref_pos"]
                                        rest_ref_rot = seat["rest_ref_rot"]
                                        rest_ref_t = seat["rest_ref_t"]
                                        hold_locked = seat["hold_locked"]
                                        hold_still_since = seat["hold_still_since"]
                                        hold_freeze_pos = seat["hold_freeze_pos"]
                                        hold_ref_dp = seat["hold_ref_dp"]
                                        clutch_log = None
                                        last_q_cmd = seat["last_q_cmd"]
                                        last_dq_cmd = seat["last_dq_cmd"]
                                        q_pref_ik = q_meas_r.copy()
                                        wrist_target_q7 = float(q_meas_r[6])
                                except Exception as exc:
                                    loop_rate.newline()
                                    print(
                                        f"\n  [clutch-undo] retrace command failed: {exc}"
                                    )
                            elif not clutch_undo.operator_blocked and not robot_unresponsive:
                                if command.clutch_engaged:
                                    if (
                                        command.clutch_serial != anchor_serial
                                        or anchor_pos is None
                                    ):
                                        anchor_serial = command.clutch_serial
                                        anchor_pos = robot_pos.copy()
                                        anchor_rot = robot_rot.copy()
                                        prev_target_pos = robot_pos.copy()
                                        prev_target_rot = robot_rot.copy()
                                        target_vel_pos = np.zeros(3, dtype=float)
                                        target_vel_rot = np.zeros(3, dtype=float)
                                        hand_gate_pos = None
                                        hand_gate_rot = None
                                        rest_ref_pos = None
                                        rest_ref_rot = None
                                        rest_ref_t = None
                                        q_pref_ik = np.asarray(joint_pos[:7], dtype=float).copy()
                                        _hand0 = (
                                            command.clutch_translation.copy()
                                            if command.clutch_translation is not None
                                            else np.zeros(3, dtype=float)
                                        )
                                        _rot0 = (
                                            command.clutch_rotation.copy()
                                            if command.clutch_rotation is not None
                                            else np.eye(3, dtype=float)
                                        )
                                        clutch_log = {
                                            "t0": now,
                                            "last_t": now,
                                            "last_dp": _hand0.copy(),
                                            "last_dR": _rot0.copy(),
                                            "ee_pos0": robot_pos.copy(),
                                            "ee_rot0": robot_rot.copy(),
                                            "last_hand_speed": 0.0,
                                            "last_hand_ang": 0.0,
                                            "peak_hand_speed": 0.0,
                                            "peak_hand_ang": 0.0,
                                            "peak_dp_norm": 0.0,
                                            "peak_dR_deg": 0.0,
                                            "dp_hist": [],
                                            "total_ticks": 0,
                                            "rot_dom_ticks": 0,
                                            "limited_ticks": 0,
                                            "last_fine_scale": 1.0,
                                        }
                                        fine_motion_scale = 1.0
                                        local_pos_gain = 1.0
                                        wrist_target_q7 = float(joint_pos[6])
                                        wrist_vel_q7 = 0.0
                                        last_wrist_time = None
                                        hold_locked = False
                                        hold_still_since = None
                                        hold_freeze_pos = None
                                        hold_ref_dp = None
                                        loop_rate.newline()
                                        # print(
                                        #     "[study-clutch] START\n"
                                        #     f"  EE pos      {_fmt_vec3(robot_pos)}\n"
                                        #     f"  limits      lin≤{takeover_max_linear_speed:.2f} m/s  "
                                        #     f"ang≤{takeover_max_angular_speed:.2f} rad/s  "
                                        #     f"lead≤{takeover_max_lead_m:.3f} m",
                                        #     flush=True,
                                        # )
                                        clutch_undo.begin_clutch(
                                            joint_pos[:7],
                                            robot_pos,
                                            robot_rot,
                                            recorder_seq=last_sequence,
                                        )

                                    hand = command.clutch_translation
                                    desired_pos = (
                                        anchor_pos + hand
                                        if (command.allow_translation and hand is not None)
                                        else anchor_pos.copy()
                                    )
                                    ctrl_dp = (
                                        np.asarray(hand, dtype=float).reshape(3)
                                        if hand is not None
                                        else np.zeros(3, dtype=float)
                                    )
                                    if (
                                        command.allow_rotation
                                        and command.clutch_rotation is not None
                                        and anchor_rot is not None
                                    ):
                                        delta_rot_cmd = np.asarray(
                                            command.clutch_rotation, dtype=float
                                        ).reshape(3, 3)
                                        rot_cmd_deg = float(
                                            np.degrees(
                                                np.linalg.norm(
                                                    SciRotation.from_matrix(
                                                        delta_rot_cmd
                                                    ).as_rotvec()
                                                )
                                            )
                                        )
                                        rot_dominant = (
                                            rot_cmd_deg >= rot_dom_min_rot_deg
                                            and float(np.linalg.norm(ctrl_dp))
                                            < rot_dom_max_pos_m
                                        )
                                        if (
                                            float(np.linalg.norm(ctrl_dp))
                                            >= trans_primary_min_pos_m
                                            and rot_cmd_deg <= trans_primary_max_rot_deg
                                            and not rot_dominant
                                        ):
                                            delta_rot_cmd = np.eye(3, dtype=float)
                                        if (
                                            wrist_joystick_only
                                            and not rot_dominant
                                        ):
                                            align = yaw_to_wrist_sign(anchor_rot)
                                            if abs(align) >= yaw_to_wrist_min_align:
                                                (
                                                    _yaw_raw,
                                                    yaw_free_rot,
                                                    yaw_cond,
                                                ) = split_yaw_about_z(delta_rot_cmd)
                                                if yaw_cond >= yaw_to_wrist_min_cond:
                                                    delta_rot_cmd = yaw_free_rot
                                        desired_rot = delta_rot_cmd @ anchor_rot
                                    else:
                                        desired_rot = anchor_rot.copy()

                                    if clutch_log is not None and hand is not None:
                                        dp_now = np.asarray(hand, dtype=float).reshape(3)
                                        dR_now = (
                                            np.asarray(
                                                command.clutch_rotation, dtype=float
                                            ).reshape(3, 3)
                                            if command.clutch_rotation is not None
                                            else np.eye(3, dtype=float)
                                        )
                                        dt_h = max(now - clutch_log["last_t"], 1e-3)
                                        v_h = float(
                                            np.linalg.norm(dp_now - clutch_log["last_dp"])
                                            / dt_h
                                        )
                                        w_h = float(
                                            np.linalg.norm(
                                                SciRotation.from_matrix(
                                                    dR_now @ clutch_log["last_dR"].T
                                                ).as_rotvec()
                                            )
                                            / dt_h
                                        )
                                        clutch_log["peak_hand_speed"] = max(
                                            clutch_log["peak_hand_speed"], v_h
                                        )
                                        clutch_log["peak_hand_ang"] = max(
                                            clutch_log["peak_hand_ang"], w_h
                                        )
                                        clutch_log["last_hand_speed"] = v_h
                                        clutch_log["last_hand_ang"] = w_h
                                        dp_n = float(np.linalg.norm(dp_now))
                                        dR_n = float(
                                            np.linalg.norm(
                                                SciRotation.from_matrix(dR_now).as_rotvec()
                                            )
                                        )
                                        clutch_log["peak_dp_norm"] = max(
                                            clutch_log["peak_dp_norm"], dp_n
                                        )
                                        clutch_log["peak_dR_deg"] = max(
                                            clutch_log["peak_dR_deg"],
                                            float(np.degrees(dR_n)),
                                        )
                                        clutch_log["last_dp"] = dp_now.copy()
                                        clutch_log["last_dR"] = dR_now.copy()
                                        clutch_log["last_t"] = now
                                        clutch_log["total_ticks"] += 1
                                        hist = clutch_log["dp_hist"]
                                        hist.append(dp_now.copy())
                                        if len(hist) > local_hist_len:
                                            del hist[: len(hist) - local_hist_len]
                                        local_target = local_working_volume_scale(
                                            np.asarray(hist, dtype=float),
                                            extent_lo_m=local_extent_lo_m,
                                            extent_hi_m=local_extent_hi_m,
                                            floor=local_gain_floor,
                                        )
                                        local_pos_gain = (
                                            (1.0 - local_gain_ema) * local_pos_gain
                                            + local_gain_ema * local_target
                                        )

                                    # Subtractive hand deadband with local working-volume gain.
                                    if hand_gate_pos is None:
                                        hand_gate_pos = desired_pos.copy()
                                    _hstep = desired_pos - hand_gate_pos
                                    _hn = float(np.linalg.norm(_hstep))
                                    _gain = float(
                                        np.clip(local_pos_gain, local_gain_floor, 1.0)
                                    )
                                    if _hn > takeover_hand_db_m > 0.0:
                                        hand_gate_pos = hand_gate_pos + _gain * _hstep * (
                                            (_hn - takeover_hand_db_m) / _hn
                                        )
                                    elif takeover_hand_db_m <= 0.0:
                                        hand_gate_pos = hand_gate_pos + _gain * _hstep
                                    desired_pos = hand_gate_pos.copy()

                                    hand_v_now = float(
                                        (clutch_log or {}).get("last_hand_speed", 0.0)
                                    )
                                    hand_w_now = float(
                                        (clutch_log or {}).get("last_hand_ang", 0.0)
                                    )
                                    fine_target = fine_motion_velocity_scale(
                                        hand_v_now,
                                        hand_w_now,
                                        v_lo=fine_hand_v_lo,
                                        v_hi=fine_hand_v_hi,
                                        w_lo=fine_hand_w_lo,
                                        w_hi=fine_hand_w_hi,
                                        floor=fine_cap_floor,
                                    )
                                    fine_target = min(fine_target, max(_gain, fine_cap_floor))
                                    fine_motion_scale = (
                                        (1.0 - fine_scale_ema) * fine_motion_scale
                                        + fine_scale_ema * fine_target
                                    )
                                    if clutch_log is not None:
                                        clutch_log["last_fine_scale"] = fine_motion_scale
                                    tick_lin_vel = takeover_max_linear_speed * fine_motion_scale
                                    tick_lin_acc = takeover_max_linear_accel * fine_motion_scale
                                    tick_ang_vel = takeover_max_angular_speed * fine_motion_scale
                                    tick_ang_acc = takeover_max_angular_accel * fine_motion_scale
                                    tick_target_lead = takeover_max_lead_m * (
                                        fine_lead_floor
                                        + (1.0 - fine_lead_floor) * fine_motion_scale
                                    )
                                    tick_ik_dq = takeover_ik_max_dq * (
                                        fine_ik_dq_floor
                                        + (1.0 - fine_ik_dq_floor) * fine_motion_scale
                                    )
                                    tick_ik_vel_margin = takeover_ik_vel_margin * (
                                        0.65 + 0.35 * fine_motion_scale
                                    )
                                    tick_ik_q_alpha = takeover_ik_q_smoothing * (
                                        0.45 + 0.55 * fine_motion_scale
                                    )
                                    if rot_dominant:
                                        tick_ang_vel = (
                                            takeover_max_angular_speed_rot_dom
                                            * fine_motion_scale
                                        )
                                        tick_ang_acc = (
                                            takeover_max_angular_accel_rot_dom
                                            * fine_motion_scale
                                        )
                                        if clutch_log is not None:
                                            clutch_log["rot_dom_ticks"] += 1

                                    if hand_gate_rot is None:
                                        hand_gate_rot = desired_rot.copy()
                                    _rstep = SciRotation.from_matrix(
                                        desired_rot @ hand_gate_rot.T
                                    ).as_rotvec()
                                    _rn = float(np.linalg.norm(_rstep))
                                    if _rn > takeover_hand_db_rad > 0.0:
                                        hand_gate_rot = (
                                            SciRotation.from_rotvec(
                                                _rstep * ((_rn - takeover_hand_db_rad) / _rn)
                                            ).as_matrix()
                                            @ hand_gate_rot
                                        )
                                    elif takeover_hand_db_rad <= 0.0:
                                        hand_gate_rot = desired_rot.copy()
                                    desired_rot = hand_gate_rot.copy()

                                    dt_cmd = min(
                                        max(
                                            now - (last_cmd_time or now),
                                            1e-3,
                                        ),
                                        takeover_max_command_dt_s,
                                    )
                                    if last_cmd_time is None:
                                        dt_cmd = takeover_cmd_period
                                    last_cmd_time = now

                                    if prev_target_pos is not None:
                                        desired_pos, target_vel_pos = _slew_second_order(
                                            prev_target_pos,
                                            desired_pos,
                                            target_vel_pos,
                                            dt_cmd,
                                            max_vel=tick_lin_vel,
                                            max_acc=tick_lin_acc,
                                        )
                                    lead = desired_pos - robot_pos
                                    lead_n = float(np.linalg.norm(lead))
                                    if lead_n > tick_target_lead > 0.0:
                                        desired_pos = robot_pos + lead * (
                                            tick_target_lead / lead_n
                                        )
                                        if clutch_log is not None:
                                            clutch_log["limited_ticks"] += 1
                                    target_pos = desired_pos

                                    if prev_target_rot is not None:
                                        err_vec = SciRotation.from_matrix(
                                            desired_rot @ prev_target_rot.T
                                        ).as_rotvec()
                                        step_vec, target_vel_rot = _slew_second_order(
                                            np.zeros(3, dtype=float),
                                            err_vec,
                                            target_vel_rot,
                                            dt_cmd,
                                            max_vel=tick_ang_vel,
                                            max_acc=tick_ang_acc,
                                        )
                                        desired_rot = (
                                            SciRotation.from_rotvec(step_vec).as_matrix()
                                            @ prev_target_rot
                                        )
                                    target_rot = desired_rot

                                    # Stationary hold lock (teleop_dev): freeze translation
                                    # target while the hand is still to stop Quest noise
                                    # from micro-updating IK.
                                    dp_h = (
                                        np.asarray(hand, dtype=float).reshape(3)
                                        if hand is not None
                                        else np.zeros(3, dtype=float)
                                    )
                                    v_h = float(
                                        (clutch_log or {}).get("last_hand_speed", 0.0)
                                    )
                                    if hold_locked and hold_freeze_pos is not None:
                                        reopen_pos = float(
                                            np.linalg.norm(dp_h - hold_ref_dp)
                                        )
                                        if reopen_pos >= hold_reopen_pos_m:
                                            hold_locked = False
                                            hold_still_since = None
                                        else:
                                            target_pos = hold_freeze_pos.copy()
                                            target_vel_pos = np.zeros(3, dtype=float)
                                            hand_gate_pos = target_pos.copy()
                                    if not hold_locked:
                                        still_trans = v_h <= hold_v_max
                                        if still_trans:
                                            if hold_still_since is None:
                                                hold_still_since = now
                                            elif (now - hold_still_since) >= hold_still_s:
                                                hold_locked = True
                                                hold_freeze_pos = target_pos.copy()
                                                hold_ref_dp = dp_h.copy()
                                                target_vel_pos = np.zeros(3, dtype=float)
                                        else:
                                            hold_still_since = None

                                    prev_target_pos = target_pos.copy()
                                    prev_target_rot = target_rot.copy()
                                    v_world = target_vel_pos.copy()
                                    w_world = target_vel_rot.copy()
                                    clutch_undo.sample_tick(
                                        joint_pos[:7],
                                        robot_pos,
                                        robot_rot,
                                        recorder_seq=last_sequence,
                                    )
                                else:
                                    # Clutch released: coast the command to a stop and hold
                                    # it there. The next grip re-anchors.
                                    anchor_pos = None
                                    anchor_rot = None
                                    anchor_serial = None
                                    target_vel_pos = np.zeros(3, dtype=float)
                                    target_vel_rot = np.zeros(3, dtype=float)
                                    hand_gate_pos = None
                                    hand_gate_rot = None
                                    hold_locked = False
                                    hold_still_since = None
                                    hold_freeze_pos = None
                                    hold_ref_dp = None
                                    if clutch_log is not None:
                                        clutch_undo.end_clutch(
                                            joint_pos[:7],
                                            robot_pos,
                                            robot_rot,
                                            recorder_seq=last_sequence,
                                        )
                                        loop_rate.newline()
                                        # print(
                                        #     f"  [clutch-undo] committed "
                                        #     f"#{clutch_undo.committed_count()} — "
                                        #     "undo: double-tap B "
                                        #     "(or double-tap trigger / A)",
                                        #     flush=True,
                                        # )
                                        _study_log_clutch_end(
                                            clutch_log=clutch_log,
                                            robot_pos=robot_pos,
                                            robot_rot=robot_rot,
                                            hand_dp=clutch_log.get("last_dp"),
                                            hand_dR=clutch_log.get("last_dR"),
                                            caps={
                                                "max_linear_speed": takeover_max_linear_speed,
                                                "max_angular_speed": takeover_max_angular_speed,
                                            },
                                            log_path=study_clutch_log_path,
                                        )
                                    clutch_log = None
                                    if prev_target_pos is None:
                                        prev_target_pos = robot_pos.copy()
                                    if prev_target_rot is None:
                                        prev_target_rot = robot_rot.copy()
                                    target_pos = prev_target_pos.copy()
                                    target_rot = prev_target_rot.copy()
                                    v_world = np.zeros(3)
                                    w_world = np.zeros(3)
                                    dt_cmd = min(
                                        max(
                                            now - (last_cmd_time or now),
                                            1e-3,
                                        ),
                                        takeover_max_command_dt_s,
                                    )
                                    if last_cmd_time is None:
                                        dt_cmd = takeover_cmd_period
                                    last_cmd_time = now

                            if not retrace_handled:
                                if ik_solver is not None and ik_solver.tool_offset is None:
                                    # The URDF describes the Franka hand; this arm
                                    # carries a different end-effector, so IK's
                                    # Jacobian would be computed at the wrong tool
                                    # length and every commanded rotation would
                                    # sweep an arc of that radius (measured: 3 cm of
                                    # TCP drift for a 30 deg twist). Read the true
                                    # transform off the arm rather than hard-coding
                                    # a gripper's geometry.
                                    off = ik_solver.calibrate_tool_offset(
                                        np.asarray(joint_pos[:7], dtype=float), measured_pose
                                    )
                                    _off_deg = np.rad2deg(
                                        np.linalg.norm(
                                            SciRotation.from_matrix(off[:3, :3]).as_rotvec()
                                        )
                                    )
                                    loop_rate.newline()
                                    print(
                                        "  [takeover] IK tool frame calibrated from the arm: "
                                        f"+{np.linalg.norm(off[:3, 3]) * 100:.2f} cm along the "
                                        f"tool, {_off_deg:.0f} deg rotated.",
                                        flush=True,
                                    )

                                try:
                                    if ik_solver is not None:
                                        q_meas = np.asarray(joint_pos[:7], dtype=float)
                                        if command.clutch_engaged:
                                            # Has the target gone anywhere in the last 250 ms?
                                            # Not a per-tick test: at this loop rate a slow
                                            # hand advances the target by microns per tick, so
                                            # anything instantaneous reads as stopped.
                                            if rest_ref_pos is None:
                                                rest_ref_pos = target_pos.copy()
                                                rest_ref_rot = target_rot.copy()
                                                rest_ref_t = now
                                            if (
                                                float(np.linalg.norm(target_pos - rest_ref_pos))
                                                > 3e-4
                                                or float(
                                                    np.linalg.norm(
                                                        SciRotation.from_matrix(
                                                            target_rot @ rest_ref_rot.T
                                                        ).as_rotvec()
                                                    )
                                                )
                                                > 3e-3
                                            ):
                                                rest_ref_pos = target_pos.copy()
                                                rest_ref_rot = target_rot.copy()
                                                rest_ref_t = now
                                            target_at_rest = (now - (rest_ref_t or now)) >= 0.25
                                            # Stop commanding once the operator has parked AND
                                            # there is nothing left to do — either the arm
                                            # arrived, or it has stopped moving and a soft
                                            # impedance session is holding a standing error it
                                            # cannot close (chasing that is what used to make
                                            # the arm buzz around the goal). Both conditions
                                            # matter. Holding on closeness alone stalls slow
                                            # moves, because the target leads the arm by only
                                            # millimetres during any smooth follow; holding on
                                            # the timer alone freezes mid-approach and leaves
                                            # the gripper short of where it was pointed.
                                            arm_arrived = (
                                                float(np.linalg.norm(target_pos - robot_pos))
                                                < takeover_ik_settle_m
                                                and float(
                                                    np.linalg.norm(
                                                        SciRotation.from_matrix(
                                                            target_rot @ robot_rot.T
                                                        ).as_rotvec()
                                                    )
                                                )
                                                < takeover_ik_settle_r
                                            )
                                            arm_stopped = (
                                                float(np.max(np.abs(joint_vel))) < 0.02
                                            )
                                            rot_err_rad = float(
                                                np.linalg.norm(
                                                    SciRotation.from_matrix(
                                                        target_rot @ robot_rot.T
                                                    ).as_rotvec()
                                                )
                                            )
                                            orient_pending = (
                                                rot_err_rad > rot_dom_coast_rot_rad
                                            )
                                            if (
                                                last_q_cmd is not None
                                                and not orient_pending
                                                and (
                                                    hold_locked
                                                    or (
                                                        target_at_rest
                                                        and (
                                                            arm_arrived or arm_stopped
                                                        )
                                                    )
                                                )
                                            ):
                                                if (
                                                    wrist_joystick_only
                                                    and last_dq_cmd is not None
                                                ):
                                                    last_dq_cmd = np.asarray(
                                                        last_dq_cmd, dtype=float
                                                    ).copy()
                                                    last_dq_cmd[6] = 0.0
                                                q_cmd = _coast_or_hold(
                                                    last_q_cmd,
                                                    last_dq_cmd,
                                                    dt_cmd,
                                                    velocity_margin=tick_ik_vel_margin,
                                                )
                                            else:
                                                ik_target_pos = (
                                                    robot_pos.copy()
                                                    if rot_dominant
                                                    else target_pos
                                                )
                                                q_raw = ik_solver.step(
                                                    q_meas,
                                                    robot_pos,
                                                    robot_rot,
                                                    ik_target_pos,
                                                    target_rot,
                                                    iters=takeover_ik_iters,
                                                    q_pref=(
                                                        q_pref_ik
                                                        if q_pref_ik is not None
                                                        else q_meas
                                                    ),
                                                )
                                                alpha = float(
                                                    np.clip(tick_ik_q_alpha, 0.0, 1.0)
                                                )
                                                if last_q_cmd is None or alpha >= 1.0:
                                                    q_cmd = q_raw
                                                else:
                                                    q_cmd = (
                                                        alpha * q_raw
                                                        + (1.0 - alpha) * last_q_cmd
                                                    )
                                                if (
                                                    wrist_joystick_only
                                                    and last_q_cmd is not None
                                                ):
                                                    q_cmd[6] = float(last_q_cmd[6])
                                                    if last_dq_cmd is not None:
                                                        last_dq_cmd = np.asarray(
                                                            last_dq_cmd, dtype=float
                                                        ).copy()
                                                        last_dq_cmd[6] = 0.0
                                                q_cmd = limit_joint_step(
                                                    last_q_cmd
                                                    if last_q_cmd is not None
                                                    else q_meas,
                                                    q_cmd,
                                                    dt_cmd,
                                                    max_step=tick_ik_dq,
                                                    velocity_margin=tick_ik_vel_margin,
                                                    prev_dq=last_dq_cmd,
                                                    acceleration_margin=takeover_ik_acc_margin,
                                                )
                                                if wrist_joystick_only and last_q_cmd is not None:
                                                    q_cmd[6] = float(last_q_cmd[6])
                                        elif last_q_cmd is not None:
                                            if (
                                                wrist_joystick_only
                                                and last_dq_cmd is not None
                                            ):
                                                last_dq_cmd = np.asarray(
                                                    last_dq_cmd, dtype=float
                                                ).copy()
                                                last_dq_cmd[6] = 0.0
                                            q_cmd = _coast_or_hold(
                                                last_q_cmd,
                                                last_dq_cmd,
                                                dt_cmd,
                                                velocity_margin=tick_ik_vel_margin,
                                            )
                                        else:
                                            q_cmd = q_meas.copy()
                                        if wrist_joystick_only and q_cmd is not None:
                                            q7_min = float(
                                                _oc.get("wrist_joint_min_rad", -2.8973)
                                            )
                                            q7_max = float(
                                                _oc.get("wrist_joint_max_rad", 2.8973)
                                            )
                                            if q7_min > q7_max:
                                                q7_min, q7_max = q7_max, q7_min
                                            now_w = time.monotonic()
                                            tick_dt = (
                                                max(1e-3, now_w - last_wrist_time)
                                                if last_wrist_time is not None
                                                else max(1e-3, float(dt_cmd))
                                            )
                                            last_wrist_time = now_w
                                            held_q7 = (
                                                float(last_q_cmd[6])
                                                if last_q_cmd is not None
                                                else float(q_cmd[6])
                                            )
                                            q_cmd = np.asarray(q_cmd, dtype=float).copy()
                                            q_cmd[6] = held_q7
                                            prev_q7 = held_q7
                                            rate_cmd = float(
                                                getattr(command, "wrist_rate_rad_s", 0.0)
                                                or 0.0
                                            )
                                            if study_mode == 1:
                                                # Same as MODE=4 / pi_nonex _drive_human:
                                                # deadzone + rate/step caps, no accel
                                                # slew / 12 mrad freeze that killed stick.
                                                j7_dead = 0.16
                                                j7_rate_max = max(
                                                    float(wrist_js_max_rate), 1.20
                                                )
                                                j7_step_max = 0.045
                                                if abs(rate_cmd) < j7_dead:
                                                    desired_q7 = prev_q7
                                                    wrist_vel_q7 = 0.0
                                                    wrist_target_q7 = prev_q7
                                                else:
                                                    rate_cmd = float(
                                                        np.clip(
                                                            rate_cmd,
                                                            -j7_rate_max,
                                                            j7_rate_max,
                                                        )
                                                    )
                                                    step = float(
                                                        np.clip(
                                                            rate_cmd * tick_dt,
                                                            -j7_step_max,
                                                            j7_step_max,
                                                        )
                                                    )
                                                    desired_q7 = float(
                                                        np.clip(
                                                            prev_q7 + step,
                                                            q7_min,
                                                            q7_max,
                                                        )
                                                    )
                                                    wrist_vel_q7 = rate_cmd
                                                    wrist_target_q7 = desired_q7
                                            else:
                                                # Modes 2/3: slower capped stick.
                                                j7_rate_cap = min(
                                                    float(wrist_js_max_rate), 0.28
                                                )
                                                rate_cmd = float(
                                                    np.clip(
                                                        rate_cmd,
                                                        -j7_rate_cap,
                                                        j7_rate_cap,
                                                    )
                                                )
                                                if abs(rate_cmd) < 0.16:
                                                    rate_cmd = 0.0
                                                    wrist_vel_q7 = 0.0
                                                dv7 = rate_cmd - wrist_vel_q7
                                                dv7_max = (
                                                    float(wrist_js_max_accel) * tick_dt
                                                )
                                                if abs(dv7) > dv7_max > 0.0:
                                                    dv7 = float(np.sign(dv7)) * dv7_max
                                                wrist_vel_q7 = float(wrist_vel_q7 + dv7)
                                                if wrist_target_q7 is None:
                                                    wrist_target_q7 = prev_q7
                                                desired_q7 = float(
                                                    np.clip(
                                                        wrist_target_q7
                                                        + wrist_vel_q7 * tick_dt,
                                                        q7_min,
                                                        q7_max,
                                                    )
                                                )
                                                if (
                                                    desired_q7 <= q7_min + 1e-9
                                                    or desired_q7 >= q7_max - 1e-9
                                                ):
                                                    wrist_vel_q7 = 0.0
                                                wrist_target_q7 = desired_q7
                                                if (
                                                    abs(rate_cmd) < 1e-6
                                                    or abs(float(desired_q7) - prev_q7)
                                                    < 0.012
                                                ):
                                                    desired_q7 = prev_q7
                                                    wrist_target_q7 = prev_q7
                                                    wrist_vel_q7 = 0.0
                                            dq7_applied = float(desired_q7) - prev_q7
                                            if abs(dq7_applied) > 1e-9:
                                                q_cmd = np.asarray(q_cmd, dtype=float).copy()
                                                q_cmd[6] = desired_q7
                                                rz_tool = SciRotation.from_rotvec(
                                                    [0.0, 0.0, dq7_applied]
                                                ).as_matrix()
                                                if anchor_rot is not None:
                                                    anchor_rot = anchor_rot @ rz_tool
                                                if prev_target_rot is not None:
                                                    prev_target_rot = (
                                                        prev_target_rot @ rz_tool
                                                    )
                                                if target_rot is not None:
                                                    target_rot = target_rot @ rz_tool
                                        if last_q_cmd is not None:
                                            last_dq_cmd = q_cmd - last_q_cmd
                                            last_dq_dt = dt_cmd
                                        last_q_cmd = np.asarray(q_cmd, dtype=float).copy()
                                        # Declare the reference VELOCITY, always. Omitting
                                        # it sends franky.JointReference(position, None),
                                        # and the FR3 enforces its per-joint velocity
                                        # ceiling against the COMMANDED reference — see the
                                        # note on DEFAULT_JOINT_VELOCITY_LIMITS in
                                        # clear_franka/franka.py, "even when the arm
                                        # visibly moves slowly". With no velocity given,
                                        # the robot side derives one from the change
                                        # between references at its own 1 kHz rate, not our
                                        # ~76 Hz: a perfectly legal 0.20 rad/s step of
                                        # 2.6 mrad reads as 2.6 rad/s the instant it lands,
                                        # tripping joint_velocity_violation while the arm
                                        # crawls. Bigger steps (a slower tick, a larger
                                        # lead) spike harder, which is why it looked random
                                        # and why capping dt did not help — normal ticks
                                        # were already over. teleop_dev.py has always passed
                                        # [0.0]*7 here and has never tripped; this is the
                                        # same call.
                                        session.set_target(q_cmd, [0.0] * 7)
                                        # Localises "the arm is not moving": hand is
                                        # what arrived from the headset, cmd is what
                                        # we asked for, arm is what the robot did.
                                        # Whichever column is flat is the stage that
                                        # broke. AR_TELEOP_DEBUG=1.
                                        if takeover_teleop_debug:
                                            _n = time.monotonic()
                                            if _n - getattr(run_inference, "_pos_dbg_t", 0.0) >= 1.0:
                                                run_inference._pos_dbg_t = _n
                                                _fs = float(
                                                    (clutch_log or {}).get("last_fine_scale", 1.0)
                                                )
                                                _h = (command.clutch_translation
                                                      if command.clutch_translation is not None
                                                      else np.zeros(3))
                                                _c = q_cmd[:7] - q_meas[:7]
                                                loop_rate.newline()
                                                # print(
                                                #     f"  [pos] clutch={int(bool(command.clutch_engaged))} "
                                                #     f"hand={np.linalg.norm(_h)*100:6.2f}cm "
                                                #     f"fine={_fs:.2f} "
                                                #     f"cmd_dq={np.abs(_c).max()*1000:6.2f}mrad "
                                                #     f"tgt-arm={np.linalg.norm(target_pos - robot_pos)*100:6.2f}cm "
                                                #     f"serial={command.clutch_serial}",
                                                #     flush=True,
                                                # )
                                        applied_joint_position = np.asarray(
                                            q_cmd, dtype=float)[:7].copy()
                                        applied_joint_velocity = delta_to_joint_action(
                                            applied_joint_position - joint_pos[:7],
                                            max_joint_delta)
                                        joint_velocity_source = "position_target"
                                        # 1 = close, the DROID/π convention the
                                        # policy rows already use. Human rows
                                        # wrote 1 = open before schema 2.0.
                                        # Logged only: the jaw follows
                                        # toggle_gripper(), not this value.
                                        applied_gripper = (
                                            1.0 if gripper_closed_cmd else 0.0)
                                        applied_action = np.concatenate([
                                            applied_joint_velocity,
                                            [applied_gripper],
                                        ])
                                        action_source = "human"
                                except Exception as exc:
                                    print(f"\n  [tracker] set_target failed: {exc}")
                            prev_clutch_engaged = command.clutch_engaged
                        elif policy_active and now >= step_deadline:
                            if exterior_name not in cameras or wrist_name not in cameras:
                                if now - last_hold_warning >= 1.0:
                                    loop_rate.newline()
                                    print("  [hold] no cameras — policy cannot run")
                                    last_hold_warning = now
                                step_deadline = now + control_period
                                loop_rate.finish_tick()
                                continue
                            if chunk is None or chunk_index >= min(open_loop_horizon, len(chunk)):
                                frames = {}
                                for role, name in (("exterior", exterior_name), ("wrist", wrist_name)):
                                    frames[role] = cameras[name].get_latest_rgb()
                                stale_frames = [
                                    f"{role} {now - frame[1]:.1f}s"
                                    for role, frame in frames.items()
                                    if frame is not None and now - frame[1] > frame_stale_s
                                ]
                                if not prompt:
                                    blind_reason = "no instruction; start recording to set one"
                                elif any(frame is None for frame in frames.values()):
                                    blind_reason = "waiting for frames from both policy views"
                                elif stale_frames:
                                    blind_reason = f"camera frames stale ({', '.join(stale_frames)})"
                                elif gripper_state_cache is None:
                                    blind_reason = None
                                elif gripper_position is None:
                                    blind_reason = "waiting for gripper state"
                                elif gripper_state_age_s is None or gripper_state_age_s > gripper_stale_s:
                                    blind_reason = (
                                        "gripper state stale"
                                        if gripper_state_age_s is None
                                        else f"gripper state stale ({gripper_state_age_s:.1f}s)"
                                    )
                                else:
                                    blind_reason = None

                                if blind_reason is not None:
                                    if now - last_hold_warning >= 1.0:
                                        loop_rate.newline()
                                        print(f"  [hold] {blind_reason}")
                                        last_hold_warning = now
                                    step_deadline = now + control_period
                                    loop_rate.finish_tick()
                                    continue

                                observation = build_observation(
                                    frames["exterior"][0],
                                    frames["wrist"][0],
                                    joint_pos,
                                    gripper_position,
                                    prompt,
                                )
                                infer_start = time.monotonic()
                                with prevent_keyboard_interrupt():
                                    with _INFER_LOCK:
                                        recorder.record_policy_input(observation)
                                        policy_response = policy_client.infer(observation)
                                chunk = np.asarray(policy_response["actions"], dtype=float)
                                infer_ms = (time.monotonic() - infer_start) * 1000.0
                                # Before anything is commanded: a joint-position
                                # server read as velocities (or the reverse)
                                # would drive the arm with meaningless steps.
                                # SystemExit, not RuntimeError, which the loop
                                # treats as a recoverable controller fault.
                                mismatch = policy_action_space_mismatch(
                                    chunk, joint_pos, absolute_joints)
                                if mismatch is not None:
                                    with contextlib.suppress(Exception):
                                        session.set_target(joint_pos.copy(), [0.0] * 7)
                                    loop_rate.newline()
                                    raise SystemExit(f"  [action] STOPPED: {mismatch}")
                                hidden_final = None
                                try:
                                    hidden_final = (policy_response.get("diagnostics")
                                                    or {}).get("hidden_final")
                                except AttributeError:
                                    hidden_final = None
                                log_policy_inference(
                                    hidden_final,
                                    sequence=last_sequence,
                                    chunk=chunk,
                                    authority="policy",
                                    executed=True,
                                    infer_ms=infer_ms,
                                    task=prompt,
                                    features=policy_response,
                                )
                                if (
                                    disc_trigger is not None
                                    and hidden_final is not None
                                    and not human_control
                                ):
                                    try:
                                        disc_fired = disc_trigger.consider(hidden_final)
                                    except Exception as exc:
                                        disc_fired = False
                                        loop_rate.newline()
                                        print(
                                            f"  [disc] score failed: {exc}",
                                            flush=True,
                                        )
                                    if disc_fired:
                                        # Same path as terminal ``m``: stop commanding
                                        # and wait for the human. Consume the flag so
                                        # the top-of-loop take() does not double-fire.
                                        disc_trigger.take()
                                        grant_authority = getattr(
                                            operator, "grant_authority", None
                                        )
                                        if callable(grant_authority):
                                            grant_authority()
                                        human_control = True
                                        disc_trigger.disarm()
                                        alarm_discriminator()
                                        loop_rate.newline()
                                        print(
                                            "  [mode3] intervention via discriminator",
                                            flush=True,
                                        )
                                        # print("  HUMAN control", flush=True)
                                        buzz_takeover(True)
                                        break
                                loop_rate.record_stage("infer", infer_ms / 1000.0)
                                chunk_index = 0
                                ar_publish_ghost = True
                                # Inference blocked for tens of ms; the clock moved.
                                now = time.monotonic()

                            action = chunk[chunk_index]
                            chunk_index += 1
                            action_source = "policy"

                            if absolute_joints:
                                # Command the target itself, as MODE=policy does;
                                # the server already added the current joints.
                                q_to, capped = absolute_joint_target(
                                    action, joint_pos, max_joint_delta,
                                    lower_limits, upper_limits)
                                if capped:
                                    capped_steps += 1
                                    if now - last_cap_warning >= 1.0:
                                        last_cap_warning = now
                                        loop_rate.newline()
                                        print(
                                            "  [action] policy target more than "
                                            f"{max_joint_delta:g} rad from the arm; "
                                            f"step capped ({capped_steps} this episode)",
                                            flush=True,
                                        )
                                applied_joint_velocity = delta_to_joint_action(
                                    q_to - joint_pos, max_joint_delta)
                                joint_velocity_source = "position_target"
                            else:
                                q_to = np.clip(
                                    joint_pos + joint_action_to_delta(action[:7], max_joint_delta),
                                    lower_limits,
                                    upper_limits,
                                )
                                applied_joint_velocity = np.asarray(
                                    action[:7], dtype=float).copy()
                                joint_velocity_source = "policy_output"
                            applied_joint_position = q_to.copy()
                            applied_gripper = float(action[-1])
                            # action[0:7] is joint velocity for both models; the
                            # absolute target is in action_joint_position.
                            applied_action = np.concatenate(
                                [applied_joint_velocity, [applied_gripper]])
                            _ar_diag_step(chunk_index - 1, action, joint_pos,
                                          q_to, max_joint_delta, joint_vel)
                            step_deadline = now + control_period
                            hold_target = None
                            try:
                                # Explicit reference velocity, as in the takeover path:
                                # an omitted one is derived robot-side at 1 kHz and
                                # trips the commanded-velocity ceiling. Policy steps are
                                # larger than teleop steps, so this path is more exposed,
                                # not less.
                                session.set_target(q_to, [0.0] * 7)
                            except Exception as exc:
                                print(f"\n  [tracker] set_target failed: {exc}")

                            # DROID / openpi convention: action 0 = open, 1 = closed
                            # (same as gripper_action_to_position in pi.py). The
                            # move_width migration had this inverted, which closed
                            # the fingers when π asked to open and poisoned the
                            # closed-loop gripper observation during approach.
                            send_gripper_width(
                                _grip_close_width_m
                                if float(action[-1]) > 0.5
                                else _grip_open_width_m
                            )


                        elif not policy_active or q_to is None:
                            if hold_target is None:
                                hold_target = joint_pos.copy()
                                try:
                                    session.set_target(hold_target, [0.0] * 7)
                                except Exception as exc:
                                    print(f"\n  [tracker] set_target failed: {exc}")

                        # π goes on planning while the operator drives. submit()
                        # is non-blocking and drops the request if an inference
                        # is already running, so a slow server costs chunks,
                        # never control-loop ticks. The result is drawn and
                        # recorded but never acted on -- no set_target, no
                        # gripper command.
                        if previewer is not None and human_control and prompt:
                            if previewer.due(now):
                                _pf = {
                                    role: cameras[name].get_latest_rgb()
                                    for role, name in (("exterior", exterior_name),
                                                       ("wrist", wrist_name))
                                }
                                if (all(f is not None for f in _pf.values())
                                        and gripper_position is not None):
                                    previewer.submit(
                                        build_observation(
                                            _pf["exterior"][0],
                                            _pf["wrist"][0],
                                            joint_pos,
                                            gripper_position,
                                            prompt,
                                        ),
                                        now,
                                    )
                            _fresh = previewer.take()
                            if _fresh is not None:
                                preview_chunk = _fresh.chunk
                                ar_publish_ghost = True
                                # Same call the policy path makes, so a takeover
                                # leaves the same rows behind. executed=False:
                                # this chunk was shown, not commanded, and a
                                # reader that confused the two would be training
                                # on actions the arm never took.
                                log_policy_inference(
                                    _fresh.hidden,
                                    sequence=last_sequence,
                                    chunk=_fresh.chunk,
                                    authority="human",
                                    executed=False,
                                    infer_ms=_fresh.infer_ms,
                                    task=prompt,
                                )

                        # Camera frames only when the recorder wants them:
                        # get_latest_rgb copies a full frame per camera, which a
                        # 64 Hz loop must not do to record images at 15 Hz. They
                        # ride the step's own sequence number, so state, action
                        # and image share one index by construction.
                        record_frames = None
                        if recorder.recording and recorder.image_due():
                            record_frames = {
                                role: cameras[name].get_latest_rgb()
                                for role, name in (("exterior", exterior_name),
                                                   ("wrist", wrist_name))
                            }

                        if _AR_BRIDGE is not None:
                            rs8 = np.concatenate([joint_pos, [float(gripper_position or 0.0)]])
                            # Every tick: the deflection this fits against is a
                            # property of the tick and is gone by the next one.
                            _ar_frac_update(joint_pos, q_to,
                                            authority == "policy")
                            # Rebuilt every tick from the arm's current joints,
                            # so the ghost stays a fixed distance ahead of the arm
                            # instead of standing where the arm was when the chunk
                            # landed. Everything here is pi's own data: its
                            # actions, its delta conversion, its joint limits.
                            ghost = None
                            source = None
                            if study_mode != 1 and _AR_GHOSTS_ENABLED:
                                if authority == "policy" and chunk is not None:
                                    source = chunk[:_AR_GHOST_PUBLISH] \
                                        if _AR_GHOST_PUBLISH > 0 else chunk
                                elif human_control and preview_chunk is not None:
                                    source = preview_chunk
                            if source is not None and len(source) > 0:
                                ghost = _ar_damped_ghost(
                                    source, joint_pos, joint_action_to_delta,
                                    max_joint_delta, lower_limits, upper_limits,
                                    control_period,
                                )
                                # One diagnostic block per chunk, not per tick.
                                if ar_publish_ghost:
                                    ar_publish_ghost = False
                                    # Only the policy's own chunks are a claim
                                    # the arm is about to answer for. A preview
                                    # chunk compared against an arm the operator
                                    # is holding still measures the operator.
                                    if authority == "policy":
                                        _ar_diag_ghost(ghost, joint_pos)
                            publish_step(_AR_BRIDGE, rs8, ghost)

                        last_sequence = recorder.step(
                            ee_pos=robot_pos,
                            ee_rot=robot_rot,
                            cmd_linear_vel=v_world if human_control else np.zeros(3),
                            cmd_angular_vel=w_world if human_control else np.zeros(3),
                            buttons=command.buttons,
                            enabled=human_control or policy_active,
                            # Counted in the recorder: rising edges become
                            # human_interventions in metadata.json.
                            is_intervention=human_control,
                            # The loop's own three-state authority, so the
                            # episode's control_segments distinguish a reset or
                            # a hold from the policy actually driving.
                            authority=authority,
                            action=applied_action,
                            action_source=action_source,
                            action_joint_position=applied_joint_position,
                            action_joint_velocity=applied_joint_velocity,
                            action_gripper=applied_gripper,
                            joint_velocity_source=joint_velocity_source,
                            frames=record_frames,
                            joint_pos=joint_pos,
                            joint_vel=joint_vel,
                            joint_effort=joint_effort,
                            gripper_open=gripper_open if gripper is not None else None,
                            measured_width_m=measured_width_m,
                            motor_current_ma=motor_current_ma,
                            object_detection=object_detection,
                            measured_age_s=gripper_state_age_s,
                            ext_wrench=ext_wrench,
                            measured_linear_vel=measured_twist[:3],
                            measured_angular_vel=measured_twist[3:],
                            robot_abs_time=robot_abs_time,
                        )
                        loop_rate.finish_tick()
                        if reset_pending:
                            break
                except RobotLocked as locked:
                    loop_rate.newline()

                    def _a_held() -> bool:
                        cmd = operator.poll()
                        if cmd is None:
                            return False
                        return bool(cmd.mode_button_held)

                    def _take_a_hold_event() -> bool:
                        if _AR_BRIDGE is None:
                            return False
                        return bool(_AR_BRIDGE.take_revert_request())

                    wait_for_a_unlock(
                        robot,
                        _a_held,
                        recorder,
                        reason=str(locked),
                        on_unlock=getattr(operator, "pulse_haptic", None),
                        take_a_hold_event=_take_a_hold_event,
                    )
                except RuntimeError as e:
                    loop_rate.newline()
                    print(f"\n  Controller faulted: {e}")
                    print("  Recovering... tap button to re-enable.")
            finally:
                # Stop the preview worker before the tracker: it is a daemon
                # thread, but leaving it mid-inference means one more websocket
                # call racing the shutdown for no benefit.
                if previewer is not None:
                    previewer.stop()
                    if previewer.stats["submitted"]:
                        print(f"  [preview] {previewer.stats}", flush=True)
                try:
                    stop_tracker_motion(robot, session, join_timeout=1.0, idle_timeout_s=2.0)
                except Exception as exc:
                    # libfranka only reports a reflex when the motion is joined, so a
                    # violation that fired mid-session surfaces HERE, detached from the
                    # moment it happened.
                    loop_rate.newline()
                    print(f"\n  Tracker stop reported: {exc}")
                    raise
            if exit_after_episode:
                break



if __name__ == "__main__":
    (
        study_mode,
        study_prompt,
        overrides,
        log_outcome,
        path_name,
        disc_override,
        ckpt_id,
    ) = parse_study_argv()
    cfg = load_app_config(__file__, overrides)
    if study_mode == "sec_base":
        # No robot / zero_franky — headset Stroop baseline only.
        run_stroop_only(cfg, prompt=study_prompt, path_name=path_name)
    elif study_mode == "policy":
        from zero_franky import setup_zero_franky

        setup_zero_franky(
            cfg.zero_franky.ip, cfg.zero_franky.port,
            pub_port=cfg.zero_franky.pub_port,
        )
        run_policy_study(
            cfg,
            prompt=study_prompt,
            log_outcome=log_outcome,
            path_name=path_name,
            ckpt_id=ckpt_id,
        )
    else:
        from zero_franky import setup_zero_franky

        setup_zero_franky(
            cfg.zero_franky.ip, cfg.zero_franky.port,
            pub_port=cfg.zero_franky.pub_port,
        )
        run_inference(
            cfg,
            mode=study_mode,
            prompt=study_prompt,
            path_name=path_name,
            disc_override=disc_override,
            log_outcome=log_outcome,
        )
