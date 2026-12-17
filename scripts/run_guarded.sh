#!/usr/bin/env bash
# Run a command; kill its process group if available RAM drops below $MIN_GB (default 15). Logs peak usage.
MIN_GB=${MIN_GB:-15}
setsid "$@" & pid=$!
low=999
while kill -0 $pid 2>/dev/null; do
  avail=$(( $(awk '/MemAvailable/ {print $2}' /proc/meminfo) / 1048576 ))
  [ $avail -lt $low ] && low=$avail
  if [ $avail -lt $MIN_GB ]; then echo "WATCHDOG: ${avail} GB available, killing $pid"; kill -- -$pid; sleep 2; kill -9 -- -$pid 2>/dev/null; fi
  sleep 2
done
wait $pid; rc=$?
echo "exit $rc; lowest available RAM ${low} GB"
exit $rc
