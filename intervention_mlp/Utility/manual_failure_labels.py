#!/usr/bin/env python3
"""Tools for labelling failure moments by eye, and for reviewing those labels.

    sheet RUN --start A --end B   numbered contact sheet of frames A..B (agent + wrist view)
    signals RUN                   plot + per-frame CSV of logged gripper / end-effector state,
                                  replayed object heights and goal conditions
    render                        collect ``<dir>/labels/<run>.json`` into ``labels.csv`` and
                                  render one review video per episode plus ``index.html``;
                                  with ``--model-dir`` (a ``run_failure_horizon.py`` output) the
                                  videos go to ``<model-dir>/videos``, cover every episode the
                                  model scored and show its held-out score and alarm

A label file is ``{"run", "kind", "frame", "event", "description", "confidence",
"evidence"}`` with ``kind`` one of ``failure`` (a visible mistake), ``stall_onset``
(no mistake, the robot starts dithering), ``near_miss`` (successful episode the
human clicked on) or ``none``. ``frame`` is the 3 Hz frame index (time = frame / 3).

    python -m intervention_mlp.Utility.manual_failure_labels sheet Task3_FLR_20260717_142013 --start 0 --end 30
"""

from __future__ import annotations

import argparse
import csv
import html
import json
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from intervention_mlp.Utility.build_intervention_dataset import collect_intervention_times
from intervention_mlp.Utility.failure_times import FPS, SOURCE
from intervention_mlp.Utility.make_failure_videos import (
    GREEN,
    ORANGE,
    PURPLE,
    RED,
    STRIP_H,
    VIEW,
    alarm_text,
    goal_times,
    load_model,
    read_frames,
    score_label,
    write_video,
)

OUT = Path("experiments/manual_failure_labels")
SIM_LABELS = Path("experiments/sim_labels")
FAILURE_TIMES = Path("experiments/failure_times/failure_times.csv")
CAMERAS = {"agent": "agentview", "wrist": "robot0_eye_in_hand", "front": "frontview", "side": "sideview"}
KIND_STYLE = {"failure": (RED, "-"), "stall_onset": (RED, "--"), "near_miss": ((200, 0, 200), "-")}


def human_sec(run: str) -> float | None:
    its = collect_intervention_times(SOURCE / run / "timestamp_annotations.json", streams=("augmented", "raw"))
    return round(min(its), 3) if its else None


def video(run: str, camera: str) -> list[np.ndarray]:
    return read_frames(SOURCE / run / "videos" / "plainVideo" / f"plainVideo_{CAMERAS[camera]}.mp4")


def sheet(run: str, start: int, end: int, step: int, views: list[str], out: Path, cell: int = 220) -> None:
    streams = [video(run, v) for v in views]
    end = min(end, len(streams[0]) - 1)
    tiles = []
    for f in range(start, end + 1, step):
        tile = np.hstack([cv2.resize(s[f], (cell, cell)) for s in streams])
        tile = cv2.copyMakeBorder(tile, 26, 4, 2, 2, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        cv2.putText(tile, f"frame {f}  ({f / FPS:.2f} s)", (4, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
        tiles.append(tile)
    cols = max(1, 1320 // tiles[0].shape[1])
    tiles += [np.full_like(tiles[0], 255)] * (-len(tiles) % cols)
    grid = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
    cv2.imwrite(str(out), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))


def signal_table(run: str) -> tuple[list[str], np.ndarray, list[str]]:
    """Per-frame columns: gripper width and end-effector height (logged), object heights,
    goal conditions and replay error (replayed in sim; unreliable once the error grows)."""
    states = np.load(SOURCE / run / "raw.npz")["states"]
    sim = json.loads((SIM_LABELS / f"{run}.json").read_text())
    n = len(states)
    objects = list(sim["object_pos_per_frame"][0])

    def pad(values):
        values = np.asarray(values, dtype=float)
        return np.concatenate([values, np.full(n - len(values), np.nan)])

    cols = {"gripper_width": states[:, 6] - states[:, 7], "eef_z": states[:, 2]}
    for obj in objects:
        cols[f"z_{obj}"] = pad([p[obj][2] for p in sim["object_pos_per_frame"]])
    preds = np.asarray(sim["predicate_per_frame"], dtype=float)
    for i, name in enumerate(sim["predicates"]):
        cols[f"goal: {name}"] = pad(preds[:, i])
    cols["replay_state_err"] = pad(sim["state_err_per_frame"])
    return list(cols), np.column_stack(list(cols.values())), objects


def signals(run: str, out_dir: Path) -> None:
    names, table, objects = signal_table(run)
    frames = np.arange(len(table))
    with open(out_dir / f"{run}_signals.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "sec", *names])
        w.writerows([[f, round(f / FPS, 2), *np.round(row, 4)] for f, row in zip(frames, table)])
    col = {n: table[:, i] for i, n in enumerate(names)}
    fig, axes = plt.subplots(4, 1, figsize=(12, 9), sharex=True)
    axes[0].plot(frames, col["gripper_width"], "k")
    axes[0].set_ylabel("gripper width (m)")
    axes[1].plot(frames, col["eef_z"], "k")
    axes[1].set_ylabel("end-effector z (m)")
    for obj in objects:
        z = col[f"z_{obj}"]
        if np.nanmax(z) - np.nanmin(z) > 0.005:  # skip objects that never move
            axes[2].plot(frames, z, label=obj)
    axes[2].set_ylabel("object z (m, replay)")
    axes[2].legend(fontsize=7, ncol=3)
    for n in names:
        if n.startswith("goal: "):
            axes[3].step(frames, col[n], where="post", label=n[6:])
    axes[3].set(ylabel="goal condition", xlabel="frame (3 Hz)")
    axes[3].legend(fontsize=7)
    drift = np.flatnonzero(col["replay_state_err"] > 1e-3)
    h = human_sec(run)
    for ax in axes:
        ax.grid(alpha=0.3)
        if drift.size:
            ax.axvspan(drift[0], frames[-1], color="red", alpha=0.07)
        if h is not None:
            ax.axvline(h * FPS, color="orange", ls="--")
    title = f"{run}   human click {'-' if h is None else f'{h:.2f} s (frame {h * FPS:.1f})'}"
    if drift.size:
        title += f"   replay drifts from frame {drift[0]} (shaded; object heights unreliable there)"
    axes[0].set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / f"{run}_signals.png", dpi=90)
    plt.close(fig)


def review_strip(run: str, label: dict, rollout_sec: float | None, duration: float, model=None):
    names, table, objects = signal_table(run)
    col = {n: table[:, i] for i, n in enumerate(names)}
    t = np.arange(len(table)) / FPS
    fig, ax = plt.subplots(figsize=(2 * VIEW / 100, STRIP_H / 100), dpi=100)
    ax.plot(t, col["gripper_width"] / 0.08, color="k", lw=1, label="gripper opening")
    for obj in objects:
        z = col[f"z_{obj}"] - col[f"z_{obj}"][0]
        if np.nanmax(np.abs(z)) > 0.02:
            ax.plot(t, np.clip(z / 0.2, -1, 1), lw=1, label=f"{obj} height change")
    h = human_sec(run)
    if h is not None:
        ax.axvline(h, color=np.array(ORANGE) / 255, lw=2, ls="--", label="first human intervention")
    if label["kind"] in KIND_STYLE and label["frame"] is not None:
        color, ls = KIND_STYLE[label["kind"]]
        ax.axvline(label["frame"] / FPS, color=np.array(color) / 255, lw=2, ls=ls, label=f"manual: {label['kind']}")
    if rollout_sec is not None:
        ax.axvline(rollout_sec, color="gray", lw=1.5, ls=":", label="rollout failure time")
    for i, (_, sec) in enumerate(goal_times(SIM_LABELS, run)):
        ax.axvline(sec, color=np.array(GREEN) / 255, lw=1, ls="-.", label="goal condition first true" if i == 0 else None)
    if model:
        ax.plot(model["t"], model["score"], color=np.array(PURPLE) / 255, lw=1.2, label=score_label(model))
        if model["alarm"] is not None:
            ax.axvline(model["alarm"], color=np.array(PURPLE) / 255, lw=2, ls=":", label="model alarm")
    ax.set(xlim=(0, duration), ylim=(-1.05, 1.05), xlabel="time (s)")
    ax.legend(fontsize=6, loc="lower right", ncol=3, framealpha=0.8)
    fig.tight_layout()
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    x0, x1 = ax.transData.transform([(0, 0), (duration, 0)])[:, 0]
    plt.close(fig)
    return cv2.resize(img, (2 * VIEW, STRIP_H)), lambda sec: int(round(x0 + (x1 - x0) * sec / duration))


def compare_plot(rows: list[dict], path: Path) -> None:
    """Manual label time against the human click and against the rollout failure time."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    markers = {"failure": "o", "stall_onset": "s", "near_miss": "^"}
    for ax, key, name, short in ((axes[0], "human_sec", "first human click", "human"),
                                 (axes[1], "rollout_failure_sec", "rollout failure time", "rollout")):
        pts = [r for r in rows if r["sec"] is not None and r[key] is not None]
        for kind, m in markers.items():
            sel = [r for r in pts if r["kind"] == kind]
            if sel:
                ax.scatter([r[key] for r in sel], [r["sec"] for r in sel], marker=m, s=22, label=f"{kind} ({len(sel)})")
        lim = max([max(r[key], r["sec"]) for r in pts] + [1]) + 2
        ax.plot([0, lim], [0, lim], "k--", lw=0.8)
        gap = np.array([r["sec"] - r[key] for r in pts if r["outcome"] == "FLR"])
        ax.set(xlim=(0, lim), ylim=(0, lim), xlabel=f"{name} (s)", ylabel="manual label (s)",
               title=f"manual − {short}: median {np.median(gap):+.1f} s over {gap.size} failed episodes")
        ax.legend(fontsize=8)
        ax.title.set_fontsize(9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def render(out: Path, model_dir: Path | None = None, horizon: float = 3.0) -> None:
    rollout = {r["run"]: r["failure_sec"] for r in csv.DictReader(open(FAILURE_TIMES))}
    labels = {lab["run"]: lab for lab in (json.loads(p.read_text()) for p in sorted((out / "labels").glob("*.json")))}
    models = load_model(model_dir, horizon) if model_dir else {}
    video_dir = model_dir / "videos" if model_dir else out / "videos"
    video_dir.mkdir(exist_ok=True)
    unlabelled = {"kind": "none", "frame": None, "event": "", "confidence": "", "evidence": "",
                  "description": "no manual label (successful, no human click)"}
    rows, items = [], []
    for run in sorted(set(labels) | set(models)):
        lab = labels.get(run, {"run": run, **unlabelled})
        sec = None if lab["frame"] is None else round(lab["frame"] / FPS, 3)
        roll = float(rollout[run]) if rollout.get(run) else None
        rows.append({"run": run, "task": int(run[4]), "outcome": run.split("_")[1], "human_sec": human_sec(run),
                     "kind": lab["kind"], "frame": lab["frame"], "sec": sec, "event": lab["event"],
                     "confidence": lab["confidence"], "description": lab["description"],
                     "evidence": lab["evidence"], "rollout_failure_sec": roll})
        agent, wrist = video(run, "agent"), video(run, "wrist")
        model = models.get(run)
        strip, to_x = review_strip(run, lab, roll, len(agent) / FPS, model)
        color = KIND_STYLE.get(lab["kind"], ((0, 0, 0), ""))[0]
        title = f"{run}   manual {lab['kind']} {'-' if sec is None else sec} s   human {rows[-1]['human_sec'] or '-'} s"
        if model:
            title += f"   model alarm {alarm_text(model)} s"

        def banner_at(t, sec=sec, lab=lab, color=color):
            return (f"{lab['kind']}: {lab['event']}", color) if sec is not None and t >= sec else ("", (0, 0, 0))

        write_video(video_dir / f"{run}.mp4", title, agent, wrist, strip, to_x, banner_at)
        items.append(
            f"<section><h3>{html.escape(run)}</h3><p><b>{lab['kind']}</b> at {'-' if sec is None else sec} s "
            f"(frame {lab['frame']}) · {html.escape(lab['event'])} · confidence {lab['confidence']} · "
            f"human {rows[-1]['human_sec'] or '-'} s · rollout failure {roll if roll is not None else '-'} s"
            + (f" · model alarm {alarm_text(model)} s" if model else "") + "<br>"
            f"{html.escape(lab['description'])}<br><i>{html.escape(lab['evidence'])}</i></p>"
            f"<video controls preload=none src='{run}.mp4' width=800></video></section>"
        )
        print(f"wrote {video_dir / run}.mp4", flush=True)
    if not model_dir:
        with open(out / "labels.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        compare_plot(rows, out / "manual_vs_human_vs_rollout.png")
    (video_dir / "index.html").write_text(
        "<!doctype html><meta charset=utf-8><title>Manual failure labels</title>"
        "<body style='font-family:sans-serif;max-width:840px;margin:auto'>" + "\n".join(items)
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="mode", required=True)
    s = sub.add_parser("sheet")
    s.add_argument("run")
    s.add_argument("--start", type=int, default=0)
    s.add_argument("--end", type=int, default=10**6)
    s.add_argument("--step", type=int, default=1)
    s.add_argument("--views", nargs="+", choices=list(CAMERAS), default=["agent", "wrist"])
    s.add_argument("--out", type=Path, required=True)
    g = sub.add_parser("signals")
    g.add_argument("run")
    g.add_argument("--out-dir", type=Path, required=True)
    r = sub.add_parser("render")
    r.add_argument("--out", type=Path, default=OUT)
    r.add_argument("--model-dir", type=Path)
    r.add_argument("--horizon", type=float, default=3.0)
    args = p.parse_args()
    if args.mode == "sheet":
        sheet(args.run, args.start, args.end, args.step, args.views, args.out)
    elif args.mode == "signals":
        args.out_dir.mkdir(parents=True, exist_ok=True)
        signals(args.run, args.out_dir)
    else:
        render(args.out, args.model_dir, args.horizon)


if __name__ == "__main__":
    main()
