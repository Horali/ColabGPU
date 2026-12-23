#!/usr/bin/env bash
# Print the first important new event from the worker logs, then exit.
cd "$(dirname "$0")/.." || exit 1
L4=logs/anwar_l4.log; C1=logs/anwar_cpu1.log; C2=logs/anwar_cpu2.log; P=logs/x5_l4_probe.log; X=logs/x5_overnight_l4.log
declare -A N; for f in $L4 $C1 $C2 $P $X; do N[$f]=$(cat "$f" 2>/dev/null | wc -l); done
E='JOB LAUNCHED|JOB ERROR|JOB DONE|JOB FAILED|JOB SKIP|SAFETY ABORT|\[STOP\]|\[COMPLETE\]|GOT L4|\[split\] |Stopped the unused|ckpt final retry 5|mem_avail=[012]\.[0-9]'
i=0
while true; do
  hit=0
  for f in $L4 $C1 $C2 $P $X; do
    out=$(tail -n +$((N[$f]+1)) "$f" 2>/dev/null | grep -E "$E") && { echo "== $f"; echo "$out" | cut -c1-400; hit=1; }
  done
  [ $hit = 1 ] && exit 0
  i=$((i+1))
  if [ $((i % 20)) -eq 0 ]; then
    powershell.exe -NoProfile -Command "Get-ScheduledTask ColabGPU-Anwar-* | Where-Object { \$_.TaskName -in ('ColabGPU-Anwar-L4','ColabGPU-Anwar-CPU1') -and \$_.State -ne 'Running' } | ForEach-Object { 'WORKER STOPPED ' + \$_.TaskName }" | grep "WORKER STOPPED" && exit 0
  fi
  sleep 15
done
