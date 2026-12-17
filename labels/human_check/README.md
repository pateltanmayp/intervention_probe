# Human labelling check (30 failed episodes)

Fill in `t_fail_s` and `t_int_s` in `sheet.csv` for each video in `videos/`. Use the clock burned into the top-left
corner of the video, not your player's timeline. Step frame by frame (15 fps) and write times to 0.1 s.

- **t_fail**: the moment the failure happens.
  - *release*: the gripper opens and lets the object go somewhere other than the target.
  - *slip*: the object leaves the gripper while the gripper stays closed.
  - *release over the wrong plate* (real robot): the gripper lets the cup go over the wrong plate.
- **t_int**: the earliest moment, watching the video, at which you can tell the episode is heading for this failure,
  while taking over would still prevent it. If nothing gives it away before the failure itself, write t_int = t_fail.

Each episode is a failure of the stated type, so you don't need to judge the outcome. Use `notes` for anything
ambiguous. Sim videos show the policy's two camera views (top) above a scene camera (bottom). Real videos show the
exterior camera (left) and the wrist camera (right).

The automatic labels are in a separate file. Don't open it until you're done. To compare afterwards:

    third_party/RoboLab/.venv/bin/python scripts/human_check.py --compare labels/human_check/sheet.csv \
        --truth labels/human_check_truth.csv
