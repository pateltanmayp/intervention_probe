"""Streaming MCAP trajectory recorder with native ZED SVO2 sidecars."""

import json
import os
import queue
import re
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from mcap.well_known import MessageEncoding
from mcap.writer import CompressionType, Writer
from mcap_protobuf.schema import register_schema

from clear_franka.proto.trajectory_pb2 import (
    EpisodeMarker,
    ImageFrame,
    PolicyHidden,
    ControlInput,
    GripperState,
    JointState,
    Pose,
    Quaternion,
    RolloutStep,
    TrajectorySample,
    Twist,
    Vector3,
    Wrench,
)


# 2.0: images stamped at capture time, both action spaces per row, and
# action[7] = 1 means close for every authority. See proto/trajectory.proto.
EPISODE_SCHEMA_VERSION = "2.0"
TRAJECTORY_TOPIC = "/franka/trajectory"
ROLLOUT_TOPIC = "/franka/rollout"
# One channel per camera role; the frame carries the latest step's sequence.
IMAGE_TOPIC = "/camera/{role}/image"
HIDDEN_TOPIC = "/policy/hidden"
MARKER_TOPIC = "/episode/markers"
# Failure-detector features per inference, from serve_policy.py --samples N (policy_features.py). Not in the
# proto: saved at stop() to episode_<id>_policy_features.npz, one row per log_policy_hidden() call that had them.
FEATURE_KEYS = ("chunks", "hidden_mean", "prefix_mean")


def _encode_jpeg(image, quality: int):
    """BGR/RGB ndarray -> JPEG bytes, or None if it cannot be encoded.

    Runs on the writer thread: imencode costs milliseconds per frame and the
    control loop must not pay that to record an image.
    """
    try:
        import cv2

        ok, buf = cv2.imencode(".jpg", image,
                               [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
        return buf.tobytes() if ok else None
    except Exception:
        return None


def _iso(wall_ns: int) -> str:
    """Wall-clock nanoseconds as a local ISO-8601 timestamp."""
    return datetime.fromtimestamp(wall_ns / 1e9).astimezone().isoformat(timespec="seconds")


def _safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(name)).strip("_") or "camera"


def _values(value):
    return [] if value is None else np.asarray(value, dtype=float).tolist()


def _finite_float(value):
    if value is None:
        return None
    value = float(value)
    return value if np.isfinite(value) else None


def _vector3(value) -> Vector3:
    values = np.asarray(value, dtype=float)
    return Vector3(x=values[0], y=values[1], z=values[2])


def _wrench(value, frame: str) -> Wrench | None:
    """Build a Wrench from a 6-vector [Fx, Fy, Fz, Tx, Ty, Tz], or None if unavailable."""
    if value is None:
        return None
    values = np.asarray(value, dtype=float)
    if values.shape != (6,) or not np.all(np.isfinite(values)):
        return None
    return Wrench(force_n=_vector3(values[:3]), torque_nm=_vector3(values[3:]), frame=frame)


def _quaternion(rotation) -> Quaternion:
    """Convert a 3x3 rotation matrix to an xyzw unit quaternion."""
    m = np.asarray(rotation, dtype=float)
    trace = np.trace(m)
    if trace > 0:
        s = np.sqrt(trace + 1.0) * 2
        x, y, z, w = (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, 0.25 * s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        x, y, z, w = 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s, (m[2, 1] - m[1, 2]) / s
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        x, y, z, w = (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s, (m[0, 2] - m[2, 0]) / s
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        x, y, z, w = (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s, (m[1, 0] - m[0, 1]) / s
    norm = np.linalg.norm([x, y, z, w])
    return Quaternion(x=x / norm, y=y / norm, z=z / norm, w=w / norm)


class TrajectoryRecorder:
    """Record one episode to MCAP without doing file I/O in the control loop."""

    def __init__(self, save_dir="./data", metadata=None, cameras=None,
                 svo_compression="H264", camera_format="svo",
                 image_hz=15.0, image_quality=90):
        self._save_dir = Path(save_dir)
        self._metadata = metadata or {}
        if cameras is None:
            cameras = {}
        elif not isinstance(cameras, dict):
            cameras = {getattr(cam, "camera_id", f"camera_{i}"): cam for i, cam in enumerate(cameras)}
        self._cameras = dict(cameras)
        self._svo_compression = svo_compression
        self._camera_format = camera_format
        self._recording = False
        self._paused = False
        self._count = 0
        self._start_monotonic_ns = 0
        self._start_wall_ns = 0
        self._start_name = ""
        self._path = None
        self._episode_dir = None
        self._policy_input_video = None
        self._image_hz = float(image_hz)
        self._next_image_ns = None
        self._image_quality = int(image_quality)
        self._image_counts = {}
        # role -> [first, last, max gap] capture times in episode ns, so
        # metadata.json reports the rate that reached the mcap rather than
        # the one that was asked for.
        self._image_spans = {}
        # role -> camera, sampled on _image_thread when set; see
        # set_image_sources().
        self._image_sources = {}
        self._image_thread = None
        self._image_error = None
        self._action_rows = 0
        self._dual_action_rows = 0
        self._velocity_sources = {}
        self._hidden_count = 0
        self._hidden_shape = None
        self._rollout_count = 0
        # π keeps inferring under human control, so hidden states no longer
        # imply the policy was driving. Counted per authority because "how many
        # of these did the arm actually answer for" is the first question any
        # consumer of them has.
        self._hidden_by_authority = {}
        self._features = []
        # Moments the operator flagged mid-episode. Kept in memory as well as
        # written to the log so metadata.json can list them: the whole point is
        # to find them again without opening the mcap.
        self._markers = []
        # Contiguous runs of one authority, closed as the episode transitions.
        # The counts below say how MUCH of the episode was hand-driven; this
        # says WHICH parts, which is what a reader needs to cut an episode into
        # policy and human stretches without re-deriving them from every sample.
        self._segments = []
        # Human-intervention bookkeeping. An episode is supposed to begin
        # model-controlled, so only an auto->human transition is an
        # intervention ("the operator stepped in"). The human->auto edge is
        # the operator handing control back: still a short-B press, but NOT
        # an intervention. The sample tally gives how much of the episode was
        # hand-driven.
        #
        # _was_intervening starts None (not False) so a leading human run --
        # the operator still holding the grip as recording starts -- is a
        # startup artifact rather than a phantom first intervention.
        self._interventions = 0
        self._handbacks = 0
        self._intervention_samples = 0
        self._was_intervening = None
        self._opened_in_human_control = False
        self._leading_human_samples = 0
        self._queue = None
        self._thread = None
        self._writer_error = None

    @property
    def path(self):
        """path of the most-recent episode .mcap (valid after start/stop). """
        return self._path
        
    @property
    def recording(self) -> bool:
        return self._recording

    @property
    def paused(self) -> bool:
        return self._paused

    def pause(self) -> bool:
        """Stop appending steps without ending the episode.

        A robot that locks mid-demonstration keeps publishing its last state,
        so the trajectory would otherwise fill with identical frozen frames
        that teach the policy to stand still. Cameras keep writing: rows are
        matched to video by timestamp, so unreferenced frames are harmless,
        while stopping and restarting the writers would split the episode.

        Returns True when this call changed the state.
        """
        if not self._recording or self._paused:
            return False
        self._paused = True
        return True

    def resume(self) -> bool:
        """Append steps again after a pause. True when this call changed it."""
        if not self._recording or not self._paused:
            return False
        self._paused = False
        return True

    def toggle(self):
        self.stop() if self._recording else self.start()

    def set_metadata(self, **entries):
        self._metadata.update(entries)

    def set_image_sources(self, sources) -> None:
        """Sample these cameras on the recorder's own thread instead of per step.

        `sources` maps role ("exterior", "wrist") to a camera whose
        get_latest_rgb() returns (rgb, time.monotonic() at capture). Frames are
        then taken at image_hz on a fixed schedule whatever the control loop is
        doing, so a blocking policy inference no longer costs images, and
        image_due() reports False so callers stop fetching frames for step().
        Call between episodes; an empty mapping goes back to per-step frames.
        """
        if self._recording:
            raise RuntimeError("set_image_sources() must be called between episodes")
        self._image_sources = {
            str(role): camera for role, camera in (sources or {}).items()
            if camera is not None
        }

    def _video_filename(self, camera_name: str) -> str:
        extension = "svo2" if self._camera_format == "svo" else "mp4"
        return f"episode_{self._start_name}_{_safe_name(camera_name)}_video.{extension}"

    def start(self, episode_dirname: str | None = None):
        if self._recording:
            return
        self._count = 0
        self._paused = False
        self._interventions = 0
        self._handbacks = 0
        self._intervention_samples = 0
        self._was_intervening = None
        self._opened_in_human_control = False
        self._leading_human_samples = 0
        self._next_image_ns = None
        self._image_counts = {}
        self._image_spans = {}
        self._image_error = None
        self._action_rows = 0
        self._dual_action_rows = 0
        self._velocity_sources = {}
        self._hidden_count = 0
        self._hidden_shape = None
        self._hidden_by_authority = {}
        self._features = []
        self._rollout_count = 0
        self._markers = []
        self._segments = []
        self._start_monotonic_ns = time.monotonic_ns()
        self._start_wall_ns = time.time_ns()
        stamp = time.strftime("%Y%m%d_%H%M%S")
        prefix = os.environ.get("NONEX_EPISODE_PREFIX", "").strip()
        self._start_name = f"{prefix}_{stamp}" if prefix else stamp
        # One directory per episode. Callers may pass a folder name
        # ({label}_{stamp}); otherwise it is the start time.
        folder = (episode_dirname or "").strip() or self._start_name
        self._episode_dir = self._save_dir / folder
        self._episode_dir.mkdir(parents=True, exist_ok=True)
        self._path = self._episode_dir / f"episode_{self._start_name}.mcap"
        self._policy_input_video = None
        self._queue = queue.SimpleQueue()
        self._writer_error = None
        self._thread = threading.Thread(target=self._write_loop, daemon=False)
        self._thread.start()

        try:
            for name, camera in self._cameras.items():
                path = self._episode_dir / self._video_filename(name)
                camera.start_recording(str(path), svo_compression=self._svo_compression, format=self._camera_format)
        except Exception:
            self._queue.put(None)
            self._thread.join()
            raise

        self._recording = True
        if self._image_sources and self._image_hz > 0:
            self._image_thread = threading.Thread(
                target=self._image_loop, name="recorder-images", daemon=True)
            self._image_thread.start()
        # print("  [recorder] RECORDING started")

    def record_policy_input(self, observation: dict) -> None:
        """Append the exact images about to be sent to ``policy_client.infer``."""
        if not self._recording or self._episode_dir is None or self._path is None:
            return
        if self._policy_input_video is None:
            from clear_franka.policy_input_video import PolicyInputVideo

            self._policy_input_video = PolicyInputVideo(
                self._episode_dir, self._path.stem)
        self._policy_input_video.write(observation)

    def stop(self):
        if not self._recording:
            return
        self._recording = False
        camera_summaries = {}
        try:
            # Before the finish marker: a frame queued after it would be lost.
            if self._image_thread is not None:
                self._image_thread.join()
                self._image_thread = None
            if self._image_error is not None:
                print(f"  [recorder] image sampling stopped early: {self._image_error}")
            policy_input = self._policy_input_video
            self._policy_input_video = None
            if policy_input is not None:
                policy_input.close()
                parts = [
                    f"{path.name} ({policy_input.counts[role]} frames)"
                    for role, path in policy_input.paths.items()
                ]
                if parts:
                    print("  [recorder] policy inputs → " + ", ".join(parts))
            for name, camera in self._cameras.items():
                camera_summaries[name] = camera.stop_recording()
        finally:
            # Always hand the writer its finish marker, even when a camera or a
            # Ctrl-C broke off the block above. _recording is already False, so
            # close() would not retry: the writer thread would wait forever and
            # the .mcap be left without its footer, unreadable.
            duration_ns = max(0, time.monotonic_ns() - self._start_monotonic_ns)
            self._queue.put(("finish", duration_ns, camera_summaries))
            self._queue.put(None)
            self._thread.join()
        if self._writer_error is not None:
            raise RuntimeError(f"MCAP writer failed: {self._writer_error}") from self._writer_error
        self._write_policy_features()
        hidden_mcap_count = self._count_mcap_topic(HIDDEN_TOPIC)
        meta_path = self._write_episode_metadata(
            duration_ns, camera_summaries,
            hidden_mcap_count=hidden_mcap_count,
        )
        print(f"  [recorder] SAVED {self._count} steps to {self._path}")
        if meta_path is not None:
            marks = (f"; {len(self._markers)} operator mark(s) at states "
                     + ", ".join(str(m["sequence"]) for m in self._markers)
                     if self._markers else "")
            print(f"  [recorder] {self._interventions} human intervention(s)"
                  f"{marks}; metadata -> {meta_path.name}")
        if hidden_mcap_count != self._hidden_count:
            raise RuntimeError(
                "Hidden-state storage verification failed: recorder queued "
                f"{self._hidden_count}, but MCAP contains {hidden_mcap_count} "
                f"messages on {HIDDEN_TOPIC}."
            )
        if self._hidden_count:
            print(
                f"  [recorder] verified {hidden_mcap_count} discriminator "
                f"hidden state(s) in {HIDDEN_TOPIC}"
            )

    def metadata_path(self):
        """Path of this episode's metadata.json, or None before an episode."""
        return None if self._episode_dir is None else self._episode_dir / "metadata.json"

    def _count_mcap_topic(self, topic):
        """Count stored messages after close; indexed MCAP makes this cheap."""
        if self._path is None or not self._path.is_file():
            raise RuntimeError(f"MCAP output is missing: {self._path}")
        from mcap.reader import make_reader

        with self._path.open("rb") as stream:
            return sum(
                1
                for _schema, _channel, _message in make_reader(
                    stream
                ).iter_messages(topics=[topic])
            )

    def _write_episode_metadata(
        self, duration_ns, camera_summaries, *, hidden_mcap_count=None
    ):
        """Human-readable summary of the episode, one file per episode folder.

        Separate from repro.json on purpose: repro answers "what produced this"
        (code, checkpoint, full config) and is verbose; this answers "what IS
        this" at a glance -- when, what task, how long, what is in the folder,
        how much of it was human, and whether it succeeded. The outcome block
        starts unlabelled and is filled in by the post-episode prompt.
        """
        if self._episode_dir is None:
            return None
        duration_s = duration_ns / 1e9
        files = sorted(
            f.name for f in self._episode_dir.iterdir()
            if f.is_file() and f.name != "metadata.json"
        )
        # Samples from the first model-controlled one onward; the leading
        # human run is startup and is not part of the rollout.
        counted_samples = int(self._count) - int(self._leading_human_samples)
        image_rate_hz = {}
        image_gap_max_s = {}
        for role, (first_ns, last_ns, gap_ns) in self._image_spans.items():
            span_s = (last_ns - first_ns) / 1e9
            count = self._image_counts.get(role, 0)
            image_rate_hz[role] = (round((count - 1) / span_s, 2)
                                   if count > 1 and span_s > 0 else 0.0)
            image_gap_max_s[role] = round(gap_ns / 1e9, 3)
        record = {
            "schema_version": EPISODE_SCHEMA_VERSION,
            "episode_id": self._start_name,
            "started_at": _iso(self._start_wall_ns),
            "ended_at": _iso(self._start_wall_ns + duration_ns),
            "duration_s": round(duration_s, 3),
            "prompt": str(self._metadata.get("prompt", "") or ""),
            "samples": int(self._count),
            "sample_rate_hz": round(self._count / duration_s, 2) if duration_s > 0 else 0.0,
            "human_interventions": int(self._interventions),
            "handbacks": int(self._handbacks),
            "short_b_presses": int(self._interventions + self._handbacks),
            "intervention_samples": int(self._intervention_samples),
            "intervention_fraction": (
                round(self._intervention_samples / counted_samples, 4)
                if counted_samples else 0.0),
            "intervention_counting": {
                "definition": (
                    "human_interventions = auto->human transitions (short B "
                    "pressed while model-controlled). handbacks = human->auto "
                    "(short B during takeover; a press, not an intervention). "
                    "short_b_presses = interventions + handbacks."
                ),
                "opened_in_human_control": bool(self._opened_in_human_control),
                "leading_human_samples": int(self._leading_human_samples),
                "leading_human_excluded": bool(self._opened_in_human_control),
            },
            # Moments the operator flagged, by robot state number. Listed here
            # as well as logged so finding them again does not mean opening the
            # mcap.
            "markers": [dict(m) for m in self._markers],
            "marker_legend": (
                "Operator marks, in press order. sequence indexes "
                f"TrajectorySample.sequence; the same rows are on {MARKER_TOPIC}."
            ),
            # Which parts of the run were hand-driven, as sequence ranges into
            # the .mcap. Sample counts alone cannot answer that, and rebuilding
            # it means walking every TrajectorySample.
            "control_segments": [dict(s) for s in self._segments],
            "control_segment_legend": (
                "Contiguous authority runs, in order. sequence ranges are "
                "inclusive and index TrajectorySample.sequence. authority is "
                "human | policy | idle, where idle is a reset or a hold that "
                "neither drove; human matches is_intervention on those samples. "
                "leading=true marks an episode that opened in human control, "
                "which the intervention counters above exclude as startup."
            ),
            "contents": {
                "files": files,
                # Only topics this episode actually wrote. The channels for the
                # others exist in the mcap but carry no messages, and listing
                # them made readers go looking for data that was never there.
                "topics": {
                    topic: desc for topic, desc, written in (
                        (TRAJECTORY_TOPIC,
                         "joints, ee pose, gripper, control input, external "
                         "wrench, measured twist, applied action", True),
                        (ROLLOUT_TOPIC,
                         "reward, terminal, intervention flag, policy action",
                         self._rollout_count > 0),
                        (HIDDEN_TOPIC,
                         "π hidden state per inference, under both policy and "
                         "human control; authority/executed say which",
                         self._hidden_count > 0),
                        (MARKER_TOPIC,
                         "operator marks, keyed by robot state number",
                         bool(self._markers)),
                    ) if written
                },
                "cameras": {name: str(summary) for name, summary in
                            (camera_summaries or {}).items()},
                "images": dict(self._image_counts),
                "image_hz": self._image_hz,
                # Measured from capture times in the mcap; image_hz is the target.
                "image_rate_hz": image_rate_hz,
                "image_gap_max_s": image_gap_max_s,
                "image_timestamps": "capture time on the episode clock",
                "image_sampling": ("recorder thread" if self._image_sources
                                   else "control-loop steps"),
                "policy_hidden": {
                    "count": self._hidden_count,
                    "mcap_count": hidden_mcap_count,
                    "verified": hidden_mcap_count == self._hidden_count,
                    "shape": self._hidden_shape,
                    "dtype": "float32",
                    # The policy runs under human control too, so a hidden
                    # state no longer implies the arm followed the chunk it
                    # came from; PolicyHidden.executed says which ones it did.
                    "by_authority": dict(self._hidden_by_authority),
                },
                "policy_features": {
                    "count": len(self._features),
                    "file": (f"episode_{self._start_name}_policy_features.npz"
                             if self._features else None),
                    "shapes": ({k: list(np.shape(self._features[0][k]))
                                for k in FEATURE_KEYS} if self._features else {}),
                },
            },
            # What a fine-tune needs to pick an action space without reading
            # every row. Field meanings are in proto/trajectory.proto.
            "actions": {
                "rows_with_action": int(self._action_rows),
                "rows_with_both_action_spaces": int(self._dual_action_rows),
                "joint_velocity_source": dict(self._velocity_sources),
                "max_joint_delta_rad": self._metadata.get("max_joint_delta"),
                "legend": (
                    "action_joint_position: absolute commanded joint targets, "
                    "rad, same order as joints.position_rad. "
                    "action_joint_velocity: DROID-normalized joint velocity, "
                    "per-step delta = value * max_joint_delta_rad, identical to "
                    "action[0:7]. action_gripper: 1 = close, 0 = open, every "
                    "authority, identical to action[7]. joint_velocity_source "
                    "counts rows by origin: policy_output = emitted by a "
                    "joint-velocity policy; position_target = derived from the "
                    "commanded target minus the measured joints (teleop, "
                    "joint-position policy)."
                ),
            },
            # -1 = unlabelled; the post-episode prompt fills this in.
            "outcome": {"success": -1, "failure_mode": None, "note": "",
                        "deleted": False},
        }
        path = self._episode_dir / "metadata.json"
        try:
            path.write_text(json.dumps(record, indent=2) + "\n")
        except OSError as exc:
            print(f"  [recorder] could not write metadata.json: {exc}")
            return None
        return path

    def step(self, ee_pos, ee_rot, cmd_linear_vel, cmd_angular_vel,
             buttons, enabled, joint_pos=None, joint_vel=None, joint_effort=None,
             gripper_open=None, measured_width_m=None, motor_current_ma=None,
             object_detection=None, measured_age_s=None,
             ext_wrench=None, measured_linear_vel=None, measured_angular_vel=None,
             robot_abs_time=None, is_intervention=False,
             action=None, action_source="", frames=None, authority=None,
             action_joint_position=None, action_joint_velocity=None,
             action_gripper=None, joint_velocity_source=None):
        """Record one robot observation+action sample. Returns its sequence number
        (for joining a later log_rollout_step() call to it), or None if not recording.

        action_joint_position / action_joint_velocity / action_gripper are the
        same step's action in both spaces (see proto/trajectory.proto).
        joint_velocity_source is "policy_output" or "position_target" and is
        only tallied into metadata.json, not stored per row."""
        if not self._recording or self._paused:
            return None
        now_intervening = bool(is_intervention)
        if self._was_intervening is None:
            # First sample of the episode. Human control here means the
            # operator had not let go yet; that is not an intervention.
            if now_intervening:
                self._opened_in_human_control = True
        elif now_intervening and not self._was_intervening:
            self._interventions += 1          # auto -> human: stepped in
        elif self._was_intervening and not now_intervening:
            self._handbacks += 1              # human -> auto: gave control back
        if now_intervening:
            # A leading human run is startup, not hand-driven episode time.
            if self._opened_in_human_control and self._interventions == 0:
                self._leading_human_samples += 1
            else:
                self._intervention_samples += 1
        self._was_intervening = now_intervening
        elapsed_ns = time.monotonic_ns() - self._start_monotonic_ns
        self._extend_segment(authority, now_intervening, self._count, elapsed_ns)
        pose = None if ee_pos is None or ee_rot is None else Pose(
            position_m=_vector3(ee_pos),
            orientation=_quaternion(ee_rot),
            parent_frame="base",
            child_frame="fr3_hand_tcp",
        )
        sample = TrajectorySample(
            sequence=self._count,
            episode_time_ns=elapsed_ns,
            joints=JointState(
                position_rad=_values(joint_pos),
                velocity_rad_s=_values(joint_vel),
                effort_nm=_values(joint_effort),
            ),
            control=ControlInput(
                commanded_twist=Twist(
                    linear_m_s=_vector3(cmd_linear_vel),
                    angular_rad_s=_vector3(cmd_angular_vel),
                    frame="base",
                ),
                buttons=int(buttons),
                enabled=bool(enabled),
            ),
        )
        if pose is not None:
            sample.end_effector_pose.CopyFrom(pose)
        wrench = _wrench(ext_wrench, "stiffness")
        if wrench is not None:
            sample.external_wrench.CopyFrom(wrench)
        if measured_linear_vel is not None and measured_angular_vel is not None:
            sample.measured_twist.CopyFrom(Twist(
                linear_m_s=_vector3(measured_linear_vel),
                angular_rad_s=_vector3(measured_angular_vel),
                frame="base",
            ))
        robot_time = _finite_float(robot_abs_time)
        if robot_time is not None:
            sample.robot_time_s = robot_time
        gripper_command = _finite_float(gripper_open)
        measured_width = _finite_float(measured_width_m)
        motor_current = _finite_float(motor_current_ma)
        measured_age = _finite_float(measured_age_s)
        if any(v is not None for v in (gripper_command, measured_width, motor_current, object_detection)):
            gripper_state = GripperState()
            if gripper_command is not None:
                gripper_state.commanded_open = bool(round(gripper_command))
            if measured_width is not None:
                gripper_state.width_m = measured_width
            if motor_current is not None:
                gripper_state.motor_current_ma = motor_current
            if object_detection is not None:
                gripper_state.object_detection = int(object_detection)
            if measured_age is not None:
                gripper_state.measured_age_s = measured_age
            sample.gripper.CopyFrom(gripper_state)
        # --- learning features, on the SAME sequence/clock as the state ----
        if action is not None:
            sample.action.extend(float(v) for v in _values(action))
            self._action_rows += 1
        if action_joint_position is not None:
            sample.action_joint_position.extend(_values(action_joint_position))
        if action_joint_velocity is not None:
            sample.action_joint_velocity.extend(_values(action_joint_velocity))
        gripper_action = _finite_float(action_gripper)
        if gripper_action is not None:
            sample.action_gripper = gripper_action
        if (len(sample.action_joint_position) == 7
                and len(sample.action_joint_velocity) == 7
                and gripper_action is not None):
            self._dual_action_rows += 1
            source = str(joint_velocity_source or "unspecified")
            self._velocity_sources[source] = self._velocity_sources.get(source, 0) + 1
        if action_source:
            sample.action_source = str(action_source)
        sample.is_intervention = bool(is_intervention)

        self._queue.put(("sample", elapsed_ns, sample))

        # Per-step frames, for callers that have not handed the cameras to
        # set_image_sources(). Encoding happens on the writer thread:
        # cv2.imencode costs milliseconds and the control loop cannot afford it.
        if frames and self._should_capture_images(elapsed_ns):
            for role, frame in frames.items():
                if frame is None:
                    continue
                image, capture_s = (frame if isinstance(frame, tuple)
                                    else (frame, None))
                if image is None:
                    continue
                self._queue_image(role, image, capture_s, sample.sequence)
            self._advance_image_clock(elapsed_ns)

        self._count += 1
        return sample.sequence

    def _queue_image(self, role, image, capture_s, sequence) -> bool:
        """Queue one frame stamped at its capture time on the episode clock.

        capture_s is time.monotonic() from the camera thread, so it converts to
        the episode clock directly -- comparing it against time.time() would
        silently report the epoch difference. A frame without one is stamped
        now. A frame captured before the episode began has no place on its
        clock and is dropped; returns False then.
        """
        now_ns = time.monotonic_ns()
        capture_ns = int(capture_s * 1e9) if capture_s is not None else now_ns
        elapsed_ns = capture_ns - self._start_monotonic_ns
        if elapsed_ns < 0:
            return False
        self._queue.put((
            "image", elapsed_ns, role, int(sequence), image,
            self._start_wall_ns + elapsed_ns, (now_ns - capture_ns) / 1e9,
        ))
        return True

    def _image_loop(self):
        """Take the newest frame per camera at image_hz until the episode stops.

        Runs off the control loop, which stalls for a whole policy inference and
        so cannot hold 15 Hz itself. A frame is skipped when its camera has not
        produced a new one since the last recorded: writing it again is exactly
        the duplicate image this thread exists to remove.
        """
        try:
            period_ns = int(1e9 / self._image_hz)
            next_ns = time.monotonic_ns()
            last_capture = {}
            while self._recording:
                now_ns = time.monotonic_ns()
                if now_ns < next_ns:
                    time.sleep(min(next_ns - now_ns, period_ns) / 1e9)
                    continue
                # Fixed schedule; a thread that fell a whole period behind
                # resyncs instead of bursting to catch up.
                next_ns = (next_ns + period_ns if now_ns - next_ns < period_ns
                           else now_ns + period_ns)
                # No state recorded yet means no sequence to attach a frame to.
                if self._paused or self._count == 0:
                    continue
                sequence = self._count - 1
                for role, camera in self._image_sources.items():
                    frame = camera.get_latest_rgb()
                    if frame is None or frame[0] is None:
                        continue
                    image, capture_s = frame
                    if capture_s is not None and last_capture.get(role) == capture_s:
                        continue
                    if self._queue_image(role, image, capture_s, sequence):
                        last_capture[role] = capture_s
        except Exception as error:
            self._image_error = error

    def _extend_segment(self, authority, intervening, sequence, elapsed_ns):
        """Grow the current authority run, or open a new one when it flips.

        Callers that run a policy pass their own authority, which can be "idle"
        -- a reset or a hold is neither driving nor an intervention, and calling
        it policy control would credit the model with samples it did not
        produce. Plain teleop passes nothing and gets the two-state reading.
        """
        authority = str(authority) if authority else (
            "human" if intervening else "policy")
        current = self._segments[-1] if self._segments else None
        if current is None or current["authority"] != authority:
            current = {
                "authority": authority,
                "start_sequence": int(sequence),
                "start_time_s": round(elapsed_ns / 1e9, 3),
                # The operator still holding the grip as recording starts is a
                # startup artifact, not a takeover, and the counters exclude it.
                # Flagged so a reader drops the same samples they do.
                "leading": authority == "human" and not self._segments,
            }
            self._segments.append(current)
        current["end_sequence"] = int(sequence)
        current["end_time_s"] = round(elapsed_ns / 1e9, 3)
        current["samples"] = int(sequence) - current["start_sequence"] + 1
        current["duration_s"] = round(
            current["end_time_s"] - current["start_time_s"], 3)

    def log_policy_hidden(self, sequence, hidden, *, replan_step=0, task="",
                          infer_ms=0.0, authority="policy", executed=True,
                          actions=None, features=None):
        """Store π's hidden state for one inference. Returns its shape, or None.

        Kept verbatim as float32 rather than reduced: it is opaque to this
        codebase and only interpretable by the model that produced it. Queued
        to the writer thread like everything else, so serialising a few hundred
        KB never lands on the control loop.

        The same call serves policy control and human control -- the policy runs
        either way -- so `authority`/`executed` are what distinguish a chunk the
        arm went on to follow from one it ignored. `actions` is the chunk that
        came with this hidden state; under human control the per-step `action`
        rows hold the operator's commands, so this is the only place the
        policy's proposal survives.

        `features` is the policy server's whole response: with serve_policy.py
        --samples N it holds FEATURE_KEYS, which go to the policy_features.npz
        written at stop(); otherwise it is ignored.
        """
        if not self._recording or self._paused or hidden is None:
            return None
        array = np.ascontiguousarray(np.asarray(hidden, dtype=np.float32))
        if array.ndim != 2 or array.size == 0:
            print(f"  [recorder] ignoring hidden state with shape {array.shape}; "
                  f"expected [action_horizon, hidden_width]")
            return None
        chunk = None
        if actions is not None:
            chunk = np.ascontiguousarray(np.asarray(actions, dtype=float))
            if chunk.ndim != 2 or chunk.size == 0:
                chunk = None
        elapsed_ns = time.monotonic_ns() - self._start_monotonic_ns
        self._queue.put(("hidden", elapsed_ns, int(sequence), array,
                         int(replan_step), str(task), float(infer_ms),
                         str(authority), bool(executed), chunk))
        self._hidden_count += 1
        self._hidden_shape = list(array.shape)
        self._hidden_by_authority[str(authority)] = (
            self._hidden_by_authority.get(str(authority), 0) + 1)
        if features is not None and all(k in features for k in FEATURE_KEYS):
            self._features.append({
                "sequence": int(sequence), "episode_time_ns": elapsed_ns,
                "replan_step": int(replan_step), "infer_ms": float(infer_ms),
                "authority": str(authority), "executed": bool(executed),
                **{k: np.asarray(features[k]) for k in FEATURE_KEYS}})
        return self._hidden_shape

    def _write_policy_features(self):
        """Save the logged detector features, one row per inference. Rows join to
        the .mcap by sequence (TrajectorySample.sequence, as on /policy/hidden)."""
        if not self._features:
            return None
        path = self._episode_dir / f"episode_{self._start_name}_policy_features.npz"
        np.savez(path, **{k: np.stack([f[k] for f in self._features])
                          for k in self._features[0]})
        return path

    def log_marker(self, sequence, *, replan_step=0, label=""):
        """Flag a robot state the operator called out. Returns the mark, or None.

        Keyed by the sequence of a recorded step rather than by a timestamp, so
        a mark lands on a specific robot state and joins to it the same way
        images and hidden states do. Callers pass the sequence `step()` just
        returned, which is the state the operator was looking at when they
        pressed.
        """
        if not self._recording or self._paused:
            return None
        elapsed_ns = time.monotonic_ns() - self._start_monotonic_ns
        marker = {
            "index": len(self._markers) + 1,
            "sequence": int(sequence),
            "episode_time_s": round(elapsed_ns / 1e9, 3),
            "replan_step": int(replan_step),
            "label": str(label),
        }
        self._markers.append(marker)
        self._queue.put(("marker", elapsed_ns, dict(marker)))
        return marker

    def image_due(self) -> bool:
        """True when the next step should carry camera frames.

        Exposed so the caller can skip get_latest_rgb() otherwise: that call
        copies a full frame per camera, which is not something a 64 Hz control
        loop should do to record images at 15 Hz.

        False with no cameras attached (CAMERAS=0, joints-only recording):
        callers read this as "go fetch frames", and there is nothing to fetch
        or to write them to. Also False when set_image_sources() has handed
        the cameras to the recorder's own thread.
        """
        if not self._cameras or self._image_sources:
            return False
        if not self._recording or self._paused or self._image_hz <= 0:
            return False
        elapsed_ns = time.monotonic_ns() - self._start_monotonic_ns
        return self._should_capture_images(elapsed_ns)

    def _should_capture_images(self, elapsed_ns) -> bool:
        """Rate-limit image capture without drifting off the step clock.

        The control loop runs far faster than a policy needs frames, so images
        are sampled at image_hz. Each frame carries the sequence of the step
        it was taken on; there are simply steps without images.
        """
        if self._image_hz <= 0:
            return False
        return self._next_image_ns is None or elapsed_ns >= self._next_image_ns

    def _advance_image_clock(self, elapsed_ns) -> None:
        """Schedule the next frame one period after the last DUE time, not after now.

        Re-arming from now made every frame wait for the first loop tick past a
        full period, so a ~39 Hz loop recorded its 15 Hz images at ~13 Hz. A
        loop that fell a whole period behind (a stall) resyncs rather than
        bursting.
        """
        period_ns = int(1e9 / self._image_hz)
        if (self._next_image_ns is None
                or elapsed_ns - self._next_image_ns >= period_ns):
            self._next_image_ns = elapsed_ns + period_ns
        else:
            self._next_image_ns += period_ns

    def log_rollout_step(self, sequence, reward, terminal=False, termination_reason="",
                          is_intervention=False, policy_linear_vel=None, policy_angular_vel=None,
                          policy_buttons=0, policy_enabled=False):
        """Attach RL bookkeeping to the TrajectorySample with the given `sequence`
        (as returned by step()). Only ever called from rollout.py, never teleop.py."""
        if not self._recording:
            return
        elapsed_ns = time.monotonic_ns() - self._start_monotonic_ns
        rollout_step = RolloutStep(
            sequence=int(sequence),
            reward=float(reward),
            terminal=bool(terminal),
            termination_reason=str(termination_reason),
            is_intervention=bool(is_intervention),
        )
        if policy_linear_vel is not None and policy_angular_vel is not None:
            rollout_step.policy_action.CopyFrom(ControlInput(
                commanded_twist=Twist(
                    linear_m_s=_vector3(policy_linear_vel),
                    angular_rad_s=_vector3(policy_angular_vel),
                    frame="base",
                ),
                buttons=int(policy_buttons),
                enabled=bool(policy_enabled),
            ))
        self._queue.put(("rollout", elapsed_ns, rollout_step))
        self._rollout_count += 1

    def _episode_metadata(self):
        data = {
            "schema_version": EPISODE_SCHEMA_VERSION,
            "episode_id": self._start_name,
            "start_wall_time_ns": str(self._start_wall_ns),
            "start_monotonic_time_ns": str(self._start_monotonic_ns),
            "trajectory_topic": TRAJECTORY_TOPIC,
            "joint_names": json.dumps([f"fr3_joint{i}" for i in range(1, 8)]),
            "base_frame": "base",
            "end_effector_frame": "fr3_hand_tcp",
        }
        for key, value in self._metadata.items():
            data[str(key)] = value if isinstance(value, str) else json.dumps(value)
        for name, camera in self._cameras.items():
            prefix = f"camera.{_safe_name(name)}"
            data[f"{prefix}.video_file"] = self._video_filename(name)
            data[f"{prefix}.video_format"] = self._camera_format
            data[f"{prefix}.id"] = str(getattr(camera, "camera_id", name))
            data[f"{prefix}.serial_number"] = str(getattr(camera, "serial_number", "") or "")
            data[f"{prefix}.resolution"] = str(camera.resolution)
            data[f"{prefix}.fps"] = str(camera.fps)
        return data

    def _write_loop(self):
        try:
            with open(self._path, "wb") as stream:
                writer = Writer(stream, compression=CompressionType.ZSTD)
                writer.start(profile="protobuf", library="franka-teleop")
                schema_id = register_schema(writer, TrajectorySample)
                channel_id = writer.register_channel(
                    topic=TRAJECTORY_TOPIC,
                    message_encoding=MessageEncoding.Protobuf,
                    schema_id=schema_id,
                )
                rollout_schema_id = register_schema(writer, RolloutStep)
                rollout_channel_id = writer.register_channel(
                    topic=ROLLOUT_TOPIC,
                    message_encoding=MessageEncoding.Protobuf,
                    schema_id=rollout_schema_id,
                )
                image_schema_id = register_schema(writer, ImageFrame)
                image_channels = {}       # role -> channel id, made on demand
                hidden_channel_id = None
                marker_channel_id = None
                writer.add_metadata("episode", self._episode_metadata())
                while True:
                    item = self._queue.get()
                    if item is None:
                        break
                    kind = item[0]
                    if kind == "sample":
                        _, elapsed_ns, sample = item
                        timestamp_ns = self._start_wall_ns + elapsed_ns
                        writer.add_message(
                            channel_id=channel_id,
                            log_time=timestamp_ns,
                            publish_time=timestamp_ns,
                            sequence=sample.sequence,
                            data=sample.SerializeToString(),
                        )
                    elif kind == "rollout":
                        _, elapsed_ns, rollout_step = item
                        timestamp_ns = self._start_wall_ns + elapsed_ns
                        writer.add_message(
                            channel_id=rollout_channel_id,
                            log_time=timestamp_ns,
                            publish_time=timestamp_ns,
                            sequence=rollout_step.sequence,
                            data=rollout_step.SerializeToString(),
                        )
                    elif kind == "hidden":
                        (_, elapsed_ns, seq, array, replan, task,
                         infer_ms, authority, executed, chunk) = item
                        timestamp_ns = self._start_wall_ns + elapsed_ns
                        if hidden_channel_id is None:
                            hidden_channel_id = writer.register_channel(
                                topic=HIDDEN_TOPIC,
                                message_encoding=MessageEncoding.Protobuf,
                                schema_id=register_schema(writer, PolicyHidden),
                            )
                        rec = PolicyHidden(
                            sequence=int(seq),
                            episode_time_ns=int(elapsed_ns),
                            replan_step=int(replan),
                            horizon=int(array.shape[0]),
                            width=int(array.shape[1]),
                            dtype="float32",
                            data=array.tobytes(),
                            task=str(task),
                            infer_ms=float(infer_ms),
                            authority=str(authority),
                            executed=bool(executed),
                        )
                        if chunk is not None:
                            rec.action_dim = int(chunk.shape[1])
                            rec.actions.extend(float(v) for v in chunk.reshape(-1))
                        writer.add_message(
                            channel_id=hidden_channel_id,
                            log_time=timestamp_ns, publish_time=timestamp_ns,
                            sequence=int(seq), data=rec.SerializeToString(),
                        )
                    elif kind == "marker":
                        _, elapsed_ns, marker = item
                        timestamp_ns = self._start_wall_ns + elapsed_ns
                        if marker_channel_id is None:
                            marker_channel_id = writer.register_channel(
                                topic=MARKER_TOPIC,
                                message_encoding=MessageEncoding.Protobuf,
                                schema_id=register_schema(writer, EpisodeMarker),
                            )
                        rec = EpisodeMarker(
                            sequence=int(marker["sequence"]),
                            episode_time_ns=int(elapsed_ns),
                            index=int(marker["index"]),
                            replan_step=int(marker["replan_step"]),
                            label=str(marker["label"]),
                        )
                        writer.add_message(
                            channel_id=marker_channel_id,
                            log_time=timestamp_ns, publish_time=timestamp_ns,
                            sequence=int(marker["sequence"]),
                            data=rec.SerializeToString(),
                        )
                    elif kind == "image":
                        _, elapsed_ns, role, seq, image, capture_ns, age_s = item
                        timestamp_ns = self._start_wall_ns + elapsed_ns
                        blob = _encode_jpeg(image, self._image_quality)
                        if blob is None:
                            continue
                        if role not in image_channels:
                            image_channels[role] = writer.register_channel(
                                topic=IMAGE_TOPIC.format(role=role),
                                message_encoding=MessageEncoding.Protobuf,
                                schema_id=image_schema_id,
                            )
                        h, w = image.shape[0], image.shape[1]
                        frame = ImageFrame(
                            sequence=int(seq),
                            episode_time_ns=int(elapsed_ns),
                            camera=str(role),
                            encoding="jpeg",
                            width=int(w),
                            height=int(h),
                            data=blob,
                            capture_time_ns=int(capture_ns),
                            age_s=float(age_s),
                        )
                        writer.add_message(
                            channel_id=image_channels[role],
                            log_time=timestamp_ns,
                            publish_time=timestamp_ns,
                            sequence=int(seq),
                            data=frame.SerializeToString(),
                        )
                        self._image_counts[role] = self._image_counts.get(role, 0) + 1
                        span = self._image_spans.get(role)
                        if span is None:
                            self._image_spans[role] = [elapsed_ns, elapsed_ns, 0]
                        else:
                            span[2] = max(span[2], elapsed_ns - span[1])
                            span[1] = max(span[1], elapsed_ns)
                    else:
                        _, duration_ns, camera_summaries = item
                        camera_metadata = {}
                        for name, summary in camera_summaries.items():
                            for key, value in summary.items():
                                camera_metadata[f"camera.{_safe_name(name)}.{key}"] = str(value)
                        writer.add_metadata("episode_summary", {
                            "num_steps": str(self._count),
                            "duration_ns": str(duration_ns),
                            **camera_metadata,
                        })
                writer.finish()
        except BaseException as error:
            self._writer_error = error

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def close(self):
        if self._recording:
            self.stop()
