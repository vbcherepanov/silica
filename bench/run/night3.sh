#!/bin/bash
# Remaining comparison on the fixed code: silica re-measured on 8B (two rounds, empty cache first),
# the whole 35B set, the other modalities, then the report. Earlier rows are moved aside, never deleted.
B=${BENCH_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}   # the bench folder
cd "$B" || exit 1
STAMP=$(date +%m%d-%H%M)
A=$B/results/archive-prefix-$STAMP
mkdir -p "$A/8b" "$A/35b"
echo "night3 start $(date '+%F %T') $(pmset -g batt | tail -1)"
mv results/chat/8b/silica.* "$A/8b/"
mv results/chat/35b/* "$A/35b/"
[ -d run/srv/silica/cache ] && mv run/srv/silica/cache "run/srv/silica/cache.prefix-$STAMP"
for round in 1 2; do
  ./chat_night.sh 8b silica
  mv results/chat/8b/silica.json "results/chat/8b/silica.$round.json"
  mv results/chat/8b/silica.txt "results/chat/8b/silica.$round.txt"
done
./chat_night.sh 35b
STT_LANGUAGE=en ./modal_night.sh
python3 report.py
echo "night3 done $(date '+%F %T') $(pmset -g batt | tail -1)"
