#!/usr/bin/env python3
"""Episode videos annotated with rollout failure times and human interventions.

Each video shows the agent and wrist views above a timeline of ``p(t)``
(rollout success rate from that frame), the failure time, the first human
intervention and the frames where goal conditions first hold, with a cursor at
the current frame. With ``--model-dir`` (a ``run_failure_horizon.py`` output) it
also shows that model's held-out score and alarm time. Also writes
``index.html`` listing every video.

Usage::

    python -m intervention_mlp.Utility.make_failure_videos experiments/failure_times
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import subprocess
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from intervention_mlp.Utility.failure_times import FPS, SOURCE, success_curve

VIEW = 400
STRIP_H = 260
RED, ORANGE, GREEN, PURPLE = (220, 40, 40), (240, 140, 0), (40, 160, 60), (130, 60, 180)


def read_frames(path: Path) -> list[np.ndarray]:
    cap, frames = cv2.VideoCapture(str(path)), []
    while True:
        ok, bgr = cap.read()
        if not ok:
            return frames
        frames.append(cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (VIEW, VIEW)))


def timeline(res: dict, row: dict, goals: list[tuple[str, float]], duration: float, lost: float, model=None):
    """Static timeline image and a function mapping seconds to its x pixel."""
    fig, ax = plt.subplots(figsize=(2 * VIEW / 100, STRIP_H / 100), dpi=100)
    if res:
        frames, p, n, fit = success_curve(res)
        _, p_full, _, _ = success_curve(res, deadline=False)
        t = frames / FPS
        ax.plot(t, p_full, "s", ms=2.5, color="tab:blue", alpha=0.5, label="success, fresh full budget")
        ax.errorbar(t, p, yerr=np.sqrt(p * (1 - p) / n), fmt="o", ms=3, color="k", lw=0.8, label="success by episode deadline")
        ax.step(t, fit, where="post", color="gray", lw=1, label="non-increasing fit")
        ax.axhline(lost, color="gray", ls=":", lw=0.8)
    if row["failure_sec"]:
        ax.axvline(float(row["failure_sec"]), color=np.array(RED) / 255, lw=2, label="failure time")
    if row["human_sec"]:
        ax.axvline(float(row["human_sec"]), color=np.array(ORANGE) / 255, lw=2, ls="--", label="first human intervention")
    if model:
        ax.plot(model["t"], model["score"], color=np.array(PURPLE) / 255, lw=1.2, label=score_label(model))
        if model["alarm"] is not None:
            ax.axvline(model["alarm"], color=np.array(PURPLE) / 255, lw=2, ls=":", label="model alarm")
    for i, (_, sec) in enumerate(goals):
        ax.axvline(sec, color=np.array(GREEN) / 255, lw=1, ls="-.", label="goal condition first true" if i == 0 else None)
    ax.set(xlim=(0, duration), ylim=(-0.05, 1.05), xlabel="time (s)", ylabel="probability")
    ax.legend(fontsize=6, loc="center right", ncol=2, framealpha=0.8)
    fig.tight_layout()
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    x0, x1 = ax.transData.transform([(0, 0), (duration, 0)])[:, 0]
    plt.close(fig)
    return img, lambda sec: int(round(x0 + (x1 - x0) * sec / duration))


def banner(frame_sec: float, row: dict) -> tuple[str, tuple[int, int, int]]:
    if row["failure_sec"] and frame_sec >= float(row["failure_sec"]):
        return "past failure point (rarely succeeds in time from here)", RED
    if row["human_sec"] and frame_sec >= float(row["human_sec"]):
        return "human would intervene", ORANGE
    return "", (0, 0, 0)


def render(row: dict, res: dict, goals, out: Path, lost: float, model=None) -> None:
    views = SOURCE / row["run"] / "videos" / "plainVideo"
    agent = read_frames(views / "plainVideo_agentview.mp4")
    wrist = read_frames(views / "plainVideo_robot0_eye_in_hand.mp4")
    duration = len(agent) / FPS
    strip, to_x = timeline(res, row, goals, duration, lost, model)
    strip = cv2.resize(strip, (2 * VIEW, STRIP_H))
    title = f"{row['run']}   failure {row['failure_sec'] or '-'} s   human {row['human_sec'] or '-'} s"
    if model:
        title += f"   model alarm {alarm_text(model)} s"
    write_video(out, title, agent, wrist, strip, to_x, lambda sec: banner(sec, row))


def write_video(out: Path, title: str, agent, wrist, strip, to_x, banner_at) -> None:
    """Views above a timeline strip with a cursor; ``banner_at(sec)`` gives (text, color)."""
    w, h = 2 * VIEW, 60 + VIEW + STRIP_H
    ffmpeg = subprocess.Popen(
        ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(FPS),
         "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(out)],
        stdin=subprocess.PIPE,
    )
    for i, (a, b) in enumerate(zip(agent, wrist)):
        sec = i / FPS
        canvas = np.full((h, w, 3), 255, np.uint8)
        cv2.putText(canvas, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        text, color = banner_at(sec)
        cv2.putText(canvas, f"t = {sec:5.2f} s   {text}", (8, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
        canvas[60:60 + VIEW] = np.hstack([a, b])
        s = strip.copy()
        cv2.line(s, (to_x(sec), 0), (to_x(sec), STRIP_H - 1), (0, 90, 255), 2)
        canvas[60 + VIEW:] = s
        ffmpeg.stdin.write(canvas.tobytes())
    ffmpeg.stdin.close()
    ffmpeg.wait()


def goal_times(sim_labels: Path, run: str) -> list[tuple[str, float]]:
    r = json.loads((sim_labels / f"{run}.json").read_text())
    preds = np.array(r["predicate_per_frame"], dtype=bool)
    return [(name, float(np.argmax(v)) / FPS) for name, v in zip(r["predicates"], preds.T) if v.any()]


def load_model(model_dir: Path, horizon: float) -> dict:
    """Per run: frame times, held-out score, human click and alarm time (paper evaluator, k = ±1 s)."""
    rows = list(csv.DictReader(open(model_dir / "per_frame.csv")))
    results = json.loads((model_dir / "curves" / f"h{horizon:g}_all.eval" / "results.json").read_text())
    alarms = {e["episode"]: e["model_first_sec"] for e in results["per_episode"]["k1_accuracy"]}
    out = {}
    for run in {r["run"] for r in rows}:
        mine = [r for r in rows if r["run"] == run]
        t = np.array([float(r["t_sec"]) for r in mine])
        score = np.array([float(r[f"score_h{horizon:g}"]) for r in mine])
        human = mine[0]["human_sec"]
        out[run] = {"t": t, "score": score, "alarm": alarms.get(run), "horizon": horizon, "human_sec": human}
    return out


def score_label(model: dict) -> str:
    return "model score (failure now)" if model["horizon"] == 0 else f"model P(failure within {model['horizon']:g} s)"


def alarm_text(model: dict) -> str:
    return "-" if model["alarm"] is None else f"{model['alarm']:.1f}"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out_dir", type=Path)
    p.add_argument("--sim-labels", type=Path, default=Path("experiments/sim_labels"))
    p.add_argument("--lost", type=float, default=0.2)
    p.add_argument("--model-dir", type=Path)
    p.add_argument("--horizon", type=float, default=3.0)
    args = p.parse_args()
    models = load_model(args.model_dir, args.horizon) if args.model_dir else {}
    rows = list(csv.DictReader(open(args.out_dir / "failure_times.csv")))
    labelled = {r["run"] for r in rows}
    # Successful episodes have no rollouts; show them only alongside a model.
    rows += [{"run": run, "failure_sec": "", "human_sec": m["human_sec"], "p_start": ""}
             for run, m in sorted(models.items()) if run not in labelled]
    video_dir = args.out_dir / "videos"
    video_dir.mkdir(exist_ok=True)
    items = []
    for row in rows:
        path = args.out_dir / "rollouts" / f"{row['run']}.json"
        res = json.loads(path.read_text()) if row["run"] in labelled else None
        goals = goal_times(args.sim_labels, row["run"])
        model = models.get(row["run"])
        render(row, res, goals, video_dir / f"{row['run']}.mp4", args.lost, model)
        items.append(
            f"<section><h3>{html.escape(row['run'])}</h3><p>failure {row['failure_sec'] or '-'} s · "
            f"human {row['human_sec'] or '-'} s · "
            + (f"model alarm {alarm_text(model)} s · " if model else "")
            + f"start p {row['p_start'] or '-'} · goals first true: "
            + ", ".join(f"{html.escape(n)} {s:.1f} s" for n, s in goals)
            + f"</p><video controls preload=none src='{row['run']}.mp4' width=800></video></section>"
        )
        print(f"wrote {video_dir / row['run']}.mp4", flush=True)
    (video_dir / "index.html").write_text(
        "<!doctype html><meta charset=utf-8><title>Failure times</title>"
        "<body style='font-family:sans-serif;max-width:840px;margin:auto'>" + "\n".join(items)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
