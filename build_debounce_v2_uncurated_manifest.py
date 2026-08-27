#!/usr/bin/env python3
"""Build a full (uncurated) DebounceV2 manifest pointing at in-place run videos."""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path

LIBERO_10_TASKS: list[tuple[str, str]] = [
    ("put_both_the_alphabet_soup_and_the_tomato_sauce_in_the_basket",
     "put both the alphabet soup and the tomato sauce in the basket"),
    ("put_both_the_cream_cheese_box_and_the_butter_in_the_basket",
     "put both the cream cheese box and the butter in the basket"),
    ("turn_on_the_stove_and_put_the_moka_pot_on_it",
     "turn on the stove and put the moka pot on it"),
    ("put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet_and_close_it",
     "put the black bowl in the bottom drawer of the cabinet and close it"),
    ("put_the_white_mug_on_the_left_plate_and_put_the_yellow_and_white_mug_on_the_right_plate",
     "put the white mug on the left plate and put the yellow and white mug on the right plate"),
    ("pick_up_the_book_and_place_it_in_the_back_compartment_of_the_caddy",
     "pick up the book and place it in the back compartment of the caddy"),
    ("put_the_white_mug_on_the_plate_and_put_the_chocolate_pudding_to_the_right_of_the_plate",
     "put the white mug on the plate and put the chocolate pudding to the right of the plate"),
    ("put_both_the_alphabet_soup_and_the_cream_cheese_box_in_the_basket",
     "put both the alphabet soup and the cream cheese box in the basket"),
    ("put_both_moka_pots_on_the_stove",
     "put both moka pots on the stove"),
    ("put_the_yellow_and_white_mug_in_the_microwave_and_close_it",
     "put the yellow and white mug in the microwave and close it"),
]

RUN_DIR_RE = re.compile(r"^Task(\d+)_(SCS|FLR)_(\d{8}_\d{6})$")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--source-dir",
        type=Path,
        default=Path("/home/clear/openpi/examples/libero/libero10v2debounce"),
    )
    p.add_argument(
        "--output-manifest",
        type=Path,
        default=Path(
            "/home/clear/openpi/data/libero/libero_10_v2debounce_uncurated/manifest.json"
        ),
    )
    p.add_argument("--camera", default="frontview")
    p.add_argument("--video-type", default="actionVideo", choices=("actionVideo", "plainVideo"))
    args = p.parse_args()

    source_dir = args.source_dir.resolve()
    entries: list[dict] = []
    ep_counters: dict[tuple[int, str], int] = {}

    for run_dir in sorted(source_dir.iterdir()):
        if not run_dir.is_dir():
            continue
        m = RUN_DIR_RE.match(run_dir.name)
        if not m:
            continue
        task_num = int(m.group(1))
        verdict = m.group(2)
        if task_num < 0 or task_num >= len(LIBERO_10_TASKS):
            continue
        video = run_dir / "videos" / args.video_type / f"{args.video_type}_{args.camera}.mp4"
        if not video.is_file():
            print(f"[skip] missing video: {video}")
            continue
        if video.stat().st_size == 0:
            print(f"[skip] empty video: {video}")
            continue
        outcome = "success" if verdict == "SCS" else "failure"
        key = (task_num, outcome)
        ep_counters[key] = ep_counters.get(key, 0) + 1
        task_slug, task_text = LIBERO_10_TASKS[task_num]
        plain = run_dir / "videos" / "plainVideo" / f"plainVideo_{args.camera}.mp4"
        entries.append(
            {
                "task_id": task_num + 1,
                "task_folder_id": task_num,
                "task_slug": task_slug,
                "task": task_text,
                "outcome": outcome,
                "episode": ep_counters[key],
                "camera": args.camera,
                "source_run": run_dir.name,
                "source_run_path": str(run_dir),
                "video": str(video),
                "video_plain": str(plain) if plain.is_file() else None,
                "path": str(video),
                "path_plain": str(plain) if plain.is_file() else None,
            }
        )

    out = args.output_manifest.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_dir": str(source_dir),
        "output_dir": str(out.parent),
        "suite": "libero_10",
        "camera": args.camera,
        "video_type": args.video_type,
        "curated": False,
        "selection_rule": (
            f"UNCURATED: all TaskN_SCS/FLR runs with {args.video_type}_{args.camera}.mp4; "
            "outcome=success iff SCS, failure iff FLR (folder name)."
        ),
        "num_entries": len(entries),
        "entries": entries,
    }
    out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    n_s = sum(1 for e in entries if e["outcome"] == "success")
    n_f = sum(1 for e in entries if e["outcome"] == "failure")
    print(f"Wrote {len(entries)} entries ({n_s} success / {n_f} failure) -> {out}")


if __name__ == "__main__":
    main()
