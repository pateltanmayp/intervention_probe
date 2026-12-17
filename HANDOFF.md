# Handoff: RoboLab failure-detector dataset (moved from tensor, 2026-11-18)

Brief for the Claude session on the new machine. Read this first, then `~/.claude/projects/-home-tanmayp-discriminator-isaac/memory/` (the project notes; machine-constraints.md describes the OLD machine). The full previous transcript is the `.jsonl` next to that folder. Read it only when you need a specific detail.

## Goal and deadline
Build a failure-detector dataset in RoboLab using zero-shot pi0.5 DROID joint-position (`pi05_droid_jointpos`), then port the ALERT discriminator onto it. The source discriminator is github.com/pateltanmayp/intervention_probe, branch `experimentation`. **Preliminary discriminator results are due Fri 2026-11-20, noon ET.** Leave the user time for detector work.

## First: set up here
1. Measure the machine: GPU (and who else is on it), RAM, disk, CPU. Rewrite `memory/machine-constraints.md` for this machine.
   - The user's rule: never come near disk-full or OOM, and never disturb other users' runs or files.
   - On tensor, our setup used about 50 GB of disk: uv cache 28 GB, checkpoint 12.4 GB, RoboLab with assets 9.6 GB.
   - The smoke test needed about 17 GB of GPU (server 8.8 GB, Isaac at 1 env 8.4 GB) and peaked at 13.7 GB RAM.
2. Follow `discriminator_isaac/README.md` exactly. Gotchas it already covers:
   - Never use `uv run` in RoboLab. It re-syncs without `--extra isaac50`, numpy goes to 2.x, and Isaac Sim 5.0 cameras crash with `Unable to write from unknown dtype`. Use `.venv/bin/python`. `env.sh` sets `UV_NO_SYNC=1`.
   - `scripts/serve_policy.sh` puts the openpi venv's `ptxas` on PATH, because the system one is too old for an RTX 50xx (sm_120). The new GPU may not need it; check.
   - `openpi-client` must be installed into RoboLab's venv.
   - The isaac50 sync once timed out on pypi.nvidia.com. Use `UV_HTTP_TIMEOUT=600`.
   - Isaac Sim's shutdown hides pytest's exit code. Run with `-v` and count PASSED/FAILED lines. On tensor: 417 passed, 1 skipped (Isaac Lab 3) out of 418.
3. Smoke test: the README "Run" commands (BananaInBowlTask, 5 runs).
   - Tensor numbers for comparison: 2/5 successes; env step ~330 ms (~3 it/s, 0.2× real time); server round trip ~93 ms with a 23 s first compile; 15-step action chunks at 15 Hz control.
   - Kill processes by PID. `pkill -f` once matched its own shell.

## Decisions so far
- **3 tasks** (not 4) for time; leave-one-task-out with 3 folds.
  - Survey 4 single-object candidates at about 10 episodes each: BananaInBowlTask, RubiksCubeTask (cube in bowl), WoodSpatulaToBowlTask, CannedFoodInBinTask.
  - Keep the 3 with success closest to 30–70%. Check with the user before locking them in.
  - The cube left/right/front/behind-of-bowl tasks were rejected: same scene, and they differ only in placement.
- **Natural failures only** for Friday. Small `--init-pose-noise`; near-fixed scene per task.
- **Failure-time label, computed during collection.** It marks the onset of loss of control, so that a human taking over slightly before it would have prevented the failure.
  - Release: gripper open command while holding the object and the object is not in the goal.
  - Slip: gripper still closed, but the object separates from the hand.
  - Knock: an unheld object starts moving and ends displaced, tipped or off the table.
  - Label = the onset step of the event, not when the object lands.
- **What happens after an event.** Watch W s (about 10 s).
  - Re-grasp or success: log it as a near miss with its time and continue.
  - Otherwise: failure at the event onset; end the episode W s later rather than at the timeout.
  - No event before the timeout: `no_event`, excluded from the timed eval and counted.
  - Calibrate W from the survey episodes, which run to the full timeout: how late does the policy ever recover?
- **RoboLab's event logs are too noisy for labels.** `TARGET_OBJECT_DROPPED` fires during successes and at release.
  - Use per-step sim state from `run_*.hdf5`: `states/rigid_object/<obj>/root_pose`, gripper `states/articulation/robot/joint_position[:,7]` (≈0 open, ≈0.45 holding the banana, ≈0.79 closed empty), open command `actions[:,7]` crossing 0.5, `ee_pose/position`.
  - A naive "held" test (gripper > 0.2, object lifted > 1 cm, object rigid with the hand) flickers during lowering, so smooth it.
  - Tensor smoke check: every failure was a release onto the bowl rim (banana z ≈ 0.04 m vs 0.021 on table and 0.06–0.07 in bowl). Episode 0 failed at 8.67 s, episode 2 at 11.67 s, episode 3 at 21.6 s; episode 3's releases at 9.27 s and 14.6 s were near misses.
- **Per-step logging, still to build.** What exactly to log is to be discussed with the user. Draft:
  - Extend the openpi server (`models/pi0.py` `sample_actions`) to return the token-mean action-expert final hidden state (1024-D, from `suffix_out` over the action tokens at the last denoising step). Optionally also the PaliGemma prefix (2048-D), plus agreement across several batched noise samples of the chunk.
  - From the sim: object poses, gripper state, contacts, compressed camera frames, timestamps.
  - Store as float16. Make collection resumable (`--output-folder-name`) and run it in tmux.
- **Detector to port.** MLP 1024-512-256 with dropout 0.5; 10 epochs; lr 3e-4; wd 1e-3; seed 42; LOTO folds.
  - Gripper-gated, power-law threshold tuned on validation.
  - Score the first alarm vs the failure time at ±0.5/1/2 s in whole 15 Hz frames.
  - Report the never-alarm baseline and seed or bootstrap CIs.

## Timeline (rough)
- Wed night: set up, smoke test, survey, then the labeler and logging.
- Thu: collect about 18 h (about 90 s of wall time per episode with early stopping at 1 env, about 230 episodes per task). First test lower camera render resolution and turning off the viewport video.
- Thu night to Fri morning: train and evaluate.

## User conventions (strict)
- Minimal, readable code; comments only where needed.
- Every reported number must be correct and checkable. Say how to reproduce it.
- Tell the user before committing; they may commit themselves.
  - Author: `Tanmay Patel <pateltanmayp@gmail.com>`. **No AI co-author lines.**
  - Messages: `<verb> <something>; <verb> <something>`.
- README: setup steps and how to run only. Method discussion belongs in chat.
- Use they/them for the user unless told otherwise.

