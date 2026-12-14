#!/bin/bash
# usage: srv.sh start NAME PORT -- command...   |   srv.sh stop NAME   |   srv.sh foot NAME
# Starts one server in its own state folder, records its PID tree, stops only those PIDs.
set -u
B=${BENCH_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}
QUIET_IGNORE=${QUIET_IGNORE:-WindowServer|Virtualization|com.docker|mds_stores|mdworker}   # processes allowed to be large; extend with |name
ACT=$1; NAME=$2; D=$B/run/srv/$NAME; mkdir -p "$D"
if [ "$ACT" != start ] && [ ! -s "$D/pid" ]; then echo "$NAME: no recorded pid, nothing to do"; exit 0; fi
desc() { for c in $(pgrep -P "$1"); do echo "$c"; desc "$c"; done; }
case $ACT in
start)
  PORT=$3; shift 4
  BUSY=$(ps -Ao pid,rss,args | awk 'NR>1 && $2>1500000' | grep -Ev "$QUIET_IGNORE" | cut -c1-110)
  if [ -n "$BUSY" ]; then echo "BUSY: a large process is alive, not starting"; echo "$BUSY"; exit 1; fi
  cd "$D" || exit 1
  nohup "$@" > "$D/server.log" 2>&1 &
  SPID=$!; echo "$SPID" > "$D/pid"; t0=$(date +%s)
  until curl -sf -m 3 -H "Authorization: Bearer ${AUTH:-sk-local}" "localhost:$PORT${READY:-/v1/models}" >/dev/null 2>&1; do
    sleep 1
    kill -0 "$SPID" 2>/dev/null || { echo "SERVER EXITED"; tail -5 "$D/server.log"; exit 1; }
    [ $(( $(date +%s)-t0 )) -gt "${READY_TIMEOUT:-600}" ] && { echo "NOT READY"; exit 1; }
  done
  echo "$NAME ready after $(( $(date +%s)-t0 ))s pid $SPID";;
foot)
  SPID=$(cat "$D/pid"); for P in $SPID $(desc "$SPID"); do echo "pid=$P $(footprint "$P" 2>/dev/null | grep -E 'phys_footprint(_peak)?:' | tr -s ' ' | tr '\n' ' ')"; done;;
stop)
  SPID=$(cat "$D/pid"); ALL="$SPID $(desc "$SPID" | tr '\n' ' ')"
  for p in $ALL; do kill "$p" 2>/dev/null; done
  alive=0
  for i in $(seq 1 30); do sleep 1; alive=0; for p in $ALL; do kill -0 "$p" 2>/dev/null && alive=1; done; [ $alive = 0 ] && break; done
  if [ $alive = 1 ]; then for p in $ALL; do kill -9 "$p" 2>/dev/null; done; sleep 2; fi
  rm -f "$D/pid"; echo "$NAME stopped";;
esac
