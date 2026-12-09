#!/bin/zsh
# Device-health duty cycle: training runs for RUN minutes, then every DARL training process is
# paused (SIGSTOP) for REST minutes so the Mac cools down, then resumed (SIGCONT).
# During the rest the display is turned off. If passwordless `sudo pmset` is allowed, the Mac is
# also put to real sleep with a scheduled wake; otherwise it idles (no CPU/GPU load) but stays
# awake, so training is guaranteed to resume on time. Queues must NOT run under their own
# caffeinate (it would block sleep during the rest); this script holds the Mac awake while running.
#     nohup scripts/duty_cycle.sh >> results/duty.log 2>&1 &
RUN=${RUN:-120}; REST=${REST:-30}
cd ~/DARL-Research
waitmin() { local end=$(( $(date +%s) + $1 * 60 )); while (( $(date +%s) < end )); do /bin/sleep 20; done; }
procs() { pgrep -f "DARL-Research/.venv/bin/python|scripts/tier_run.py" | while read p; do
            ps -o command= -p $p | grep -q live_overlay || echo $p; done; }
while true; do
  caffeinate -ims & CAF=$!
  echo "$(date '+%F %T') RUN for ${RUN} min (pid $CAF holds the Mac awake)"
  waitmin $RUN
  P=($(procs))
  echo "$(date '+%F %T') REST ${REST} min: pausing ${#P} processes"
  (( ${#P} )) && kill -STOP $P 2>/dev/null
  kill $CAF 2>/dev/null
  pmset displaysleepnow 2>/dev/null
  if sudo -n /usr/bin/pmset -g >/dev/null 2>&1; then
    sudo -n /usr/bin/pmset schedule wake "$(date -v+${REST}M '+%m/%d/%y %H:%M:%S')"
    echo "$(date '+%F %T') real sleep, wake scheduled"
    /bin/sleep 5; pmset sleepnow
    waitmin $REST
  else
    caffeinate -i & C2=$!   # idle but awake: no load, guaranteed resume
    waitmin $REST; kill $C2 2>/dev/null
  fi
  P=($(procs))
  (( ${#P} )) && kill -CONT $P 2>/dev/null
  echo "$(date '+%F %T') resumed ${#P} processes"
done
