#!/usr/bin/env bash
# Collect the dataset: cycle through the tasks in chunks of $CHUNK episodes. Each chunk gets its own
# seed (so starting poses differ) and folder third_party/RoboLab/output/$SUB/<task>_s<seed> (SUB=collect by
# default; set SUB=screen for pilots that should stay out of the dataset). INSTR=<type> uses that instruction
# type for every task instead of the per-task EXTRA flags; POSE="--init-pose-noise ..." replaces the per-task
# --init-pose-noise (e.g. to also pass --init-pose-objects / --init-pose-workspace). TASK_DIRS="benchmark $PWD/tasks"
# also finds the tasks defined in this repo's tasks/ folder. SEED=<n> starts the chunk seeds above n (default: above the
# highest seed already in $SUB), so a new SUB topping up an earlier collection keeps folder names unique.
# Starts the feature server if it is not up. Stops when output/collect/STOP exists, every task has
# $TARGET episodes (or its own target from $TARGETS_FILE, lines "<task> <n>", re-read before every chunk),
# free disk drops below 300 GB, or 3 chunks in a row add no episodes. Progress: output/collect/status.txt.
set -uo pipefail
source "$(dirname "$0")/../env.sh"
SUB=${SUB:-collect}
OUT="$ROOT/third_party/RoboLab/output/$SUB"
LOG="$ROOT/output/$SUB"
mkdir -p "$OUT" "$LOG"
CHUNK=${CHUNK:-15}
TARGET=${TARGET:-207}
TARGETS_FILE=${TARGETS_FILE:+$(realpath "$TARGETS_FILE")}  # absolute: the loop runs from third_party/RoboLab
read -ra TASKS <<< "${TASKS:-CannedFoodInBinTask SauceBottlesCrateTask YogurtInBowlTask}"
declare -A EXTRA=([YogurtInBowlTask]="--instruction-type specific" [CannedFoodInBinTask]="--instruction-type specific" [SauceBottlesCrateTask]="--instruction-type specific" [CoffeePotInBinTask]="--instruction-type specific" [MustardInRightBinTask]="--instruction-type specific" [MustardInLeftBinTask]="--instruction-type specific" [ToyInBinTask]="--instruction-type specific")
declare -A NOISE=()  # per-task --init-pose-noise override (m); default 0.02

status() { echo "$(date '+%F %T') $*" >> "$LOG/status.txt"; }
count() { cat "$OUT/$1"_s*/episode_results.jsonl 2>/dev/null | wc -l; }
target() { local v; [ -n "${TARGETS_FILE:-}" ] && v=$(awk -v t="$1" '$1 == t {print $2}' "$TARGETS_FILE"); echo "${v:-$TARGET}"; }
server_up() { python3 -c "import socket; socket.create_connection(('127.0.0.1', 8000), 1)" 2>/dev/null; }
ensure_server() {
  server_up && return 0
  status "starting feature server"
  XLA_PYTHON_CLIENT_MEM_FRACTION=0.35 setsid nohup "$ROOT/scripts/serve_features.sh" >> "$LOG/server.log" 2>&1 < /dev/null &
  for _ in $(seq 300); do server_up && return 0; sleep 1; done
  status "ABORT feature server did not start"; exit 1
}

seed=$(ls -d "$OUT"/*_s* 2>/dev/null | sed 's/.*_s//' | sort -n | tail -1)
seed=$(( ${seed:-0} > ${SEED:-0} ? ${seed:-0} : ${SEED:-0} ))  # SEED=<n>: seeds start above n (unique folder names across SUBs)
stalled=0
cd "$ROOT/third_party/RoboLab"
while true; do
  for task in "${TASKS[@]}"; do
    [ -e "$LOG/STOP" ] && { status "STOP file found"; exit 0; }
    free=$(df --output=avail -BG / | tail -1 | tr -dc 0-9)
    [ "$free" -ge 300 ] || { status "ABORT disk free ${free}G"; exit 1; }
    n=$(count $task)
    tgt=$(target $task)
    [ "$n" -ge "$tgt" ] && continue
    ensure_server
    seed=$((seed + 1))
    status "START $task seed $seed ($n done; GPU $(nvidia-smi --query-gpu=memory.used --format=csv,noheader), disk ${free}G free)"
    runs=$(( tgt - n < CHUNK ? tgt - n : CHUNK ))  # don't overshoot the target
    instr=${INSTR:+--instruction-type $INSTR}; instr=${instr:-${EXTRA[$task]:-}}
    pose=${POSE:---init-pose-noise ${NOISE[$task]:-0.02}}
    timeout 3h .venv/bin/python ../../scripts/collect.py --task $task --num-runs $runs --headless \
        $pose --seed $seed --output-folder-name $SUB/${task}_s$seed $instr ${TASK_DIRS:+--task-dirs $TASK_DIRS} \
        > "$LOG/${task}_s$seed.log" 2>&1
    status "END $task seed $seed exit $? ($(count $task) done)"
    [ "$(count $task)" -gt "$n" ] && stalled=0 || stalled=$((stalled + 1))
    [ "$stalled" -ge 3 ] && { status "ABORT 3 chunks in a row added no episodes"; exit 1; }
  done
  done_all=1
  for t in "${TASKS[@]}"; do [ "$(count $t)" -ge "$(target $t)" ] || done_all=0; done
  [ $done_all = 1 ] && { status "DONE"; exit 0; }
done
